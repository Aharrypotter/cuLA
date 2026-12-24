# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 pure-Python CuTeDSL fused online block-sparse indexer (Stage A).

Eliminates the multi-gigabyte FP32 compact-logit HBM scratch buffer used by
two-pass indexers (e.g. cuDNN DSA's 8 GiB compact-logit scratch) by fusing
TMA + WGMMA (``K @ Q^T`` orientation) block scoring directly with a
threshold-filtered streaming Bitonic Top-K engine in shared memory.

Key SM90 micro-architectural design (``K @ Q^T`` orientation):
- Operand A is the TMA-streamed K tile ``(BM_K=64, D)`` (16 KiB/stage at D=128);
  Operand B is the resident Q tile ``(BN_Q in {64, 128}, D)`` holding multiple
  queries per warpgroup (up to 4 queries/CTA for H=64 -> 262 FLOP/Byte).
- Head reduction runs purely in registers along WGMMA's N dimension followed by
  at most 2 ``shfl.sync.bfly`` instructions per block — **zero** head-reduction
  SMEM roundtrip and **1** barrier per K-tile.
- Exact threshold-filtered streaming Batcher Bitonic Top-K in SMEM supports
  ``1 <= top_k <= 2048`` with deterministic tie-breaking (smaller local
  ``block_id`` wins; invalid slots filled with ``-1`` / ``-inf``).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from importlib.metadata import version

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.warpgroup as warpgroup
import cutlass.memory as cutlass_memory
import cutlass.pipeline as pipeline
import cutlass.tensor_utils as tensor_utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T as _T
from packaging.specifiers import SpecifierSet

from cula._metadata import as_boundaries
from cula.hybrid.dsa import DsaSelectionPlan, _as_block_prefix, _as_nonnegative
from cula.ops._mlir_compat import llvm as _llvm

TARGET_ARCH = "sm_90a"
SUPPORTED_CUTLASS_DSL_SPECIFIER = ">=4.6.2,<4.9"
SM90_OPTIN_SMEM_LIMIT_BYTES = 227328
SMEM_ALIGNMENT_BYTES = 1024
THREADS_PER_WARP_GROUP = 128

MODE_DSA = 0
MODE_MSA = 1
_MODE_MAP = {"dsa": MODE_DSA, "csa": MODE_DSA, "qsa": MODE_DSA, "msa": MODE_MSA}

_BM_K = 64
_SENTINEL_ID = 0x7FFFFFFF  # INT32_MAX; strictly worse than any valid local block_id
_NEG_INF = float("-inf")

_supported_cutlass_dsl_versions = SpecifierSet(SUPPORTED_CUTLASS_DSL_SPECIFIER)
_compiled_indexer_cache: dict[tuple[int, int, int, int, int, int, int, int, int, int, bool, bool], object] = {}
_dummy_weights_cache: dict[tuple[int, int], torch.Tensor] = {}


@cutlass.dsl_user_op
def _fmax_f32(a: cutlass.Float32, b: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = _llvm.inline_asm(
        _T.f32(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
        "max.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _select_schedule_config(
    num_heads: int,
    head_dim: int,
    top_k: int,
) -> tuple[int, int, int, int, int, int, int]:
    """Choose ``(h_pad, k_pad, cand_cap, bn_q, q_per_wg, num_math_wgs, k_stages)`` within SM90 SMEM.

    When ``cand_cap < k_pad``, the kernel uses Partial Batcher Merge (sorting only ``cand_cap``
    elements and merging into the bottom ``cand_cap`` slots of ``top[0..k_pad-1]``), reducing
    per-query Top-K SMEM so small-H configs (``H=4/16``) saturate all WGMMA N-columns.
    """

    h_pad = _next_pow2(num_heads)
    # Since each K-tile produces BM_K = 64 blocks, K_PAD >= 64 guarantees every tile fits after <=1 flush.
    k_pad = max(_next_pow2(top_k), _BM_K)
    if k_pad > 2048:
        raise ValueError(f"top_k={top_k} exceeds maximum supported 2048")

    k_stage_bytes = _BM_K * head_dim * 2
    fixed_overhead = 2560  # mbarriers + weights + double-buffered warp counts + q-state + alignment

    cand_caps: list[int] = [k_pad]
    for c in (256, 128):
        if c < k_pad and c not in cand_caps:
            cand_caps.append(c)

    # Prefer 2 math WGs (shared TMA K stream), full BN_Q saturation, largest q_per_wg, and largest cand_cap.
    # Only shrink cand_cap (< k_pad) when needed to saturate at least 64 WGMMA N-columns (e.g. small H).
    for num_math_wgs in (2, 1):
        for bn_q in (128, 64):
            max_q = min(16, bn_q // h_pad)
            if max_q < 1:
                continue
            q_smem_per_wg = bn_q * head_dim * 2
            q_cap = max_q
            while q_cap >= 1:
                if bn_q == 128 and q_cap * h_pad <= 64:
                    break
                allowed_caps = [k_pad] if (bn_q == 128) else cand_caps
                for cand_cap in allowed_caps:
                    topk_bytes_per_q = 8 * k_pad + 8 * cand_cap
                    per_wg_bytes = (
                        ((q_smem_per_wg + 1023) // 1024) * 1024
                        + ((q_cap * topk_bytes_per_q + 1023) // 1024) * 1024
                    )
                    base_bytes = fixed_overhead + num_math_wgs * per_wg_bytes
                    for k_stages in (4, 3, 2):
                        if base_bytes + k_stages * k_stage_bytes <= SM90_OPTIN_SMEM_LIMIT_BYTES:
                            return h_pad, k_pad, cand_cap, bn_q, q_cap, num_math_wgs, k_stages
                if q_cap == 1:
                    break
                q_cap //= 2

    raise RuntimeError(
        f"Cannot fit SM90 online Top-K SMEM budget for H={num_heads}, D={head_dim}, top_k={top_k}"
    )


@functools.cache
def _require_sm90_environment(device: torch.device) -> None:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("SM90 block indexer requires CUDA tensors")
    installed_version = version("nvidia-cutlass-dsl")
    if installed_version not in _supported_cutlass_dsl_versions:
        raise RuntimeError(
            f"SM90 block indexer requires nvidia-cutlass-dsl{SUPPORTED_CUTLASS_DSL_SPECIFIER}, "
            f"found {installed_version}"
        )
    capability = torch.cuda.get_device_capability(device)
    if capability != (9, 0):
        raise RuntimeError(f"SM90 block indexer requires Hopper SM90, found {capability}")


@dataclass(frozen=True, slots=True)
class BlockIndexerPlan:
    """Host-prepared packed metadata for the SM90 fused online block indexer.

    Unlike ``DsaSelectionPlan``, no FP32 compact-logit HBM scratch budget or
    window splitting is needed because Top-K is maintained online inside SMEM.
    """

    block_size: int
    top_k: int
    cu_seqlens_q: tuple[int, ...]
    cu_seqlens_k: tuple[int, ...]
    q_causal_offsets: tuple[int, ...]

    @property
    def total_queries(self) -> int:
        return self.cu_seqlens_q[-1]

    @property
    def total_blocks(self) -> int:
        return self.cu_seqlens_k[-1]

    @property
    def num_sequences(self) -> int:
        return len(self.cu_seqlens_q) - 1

    @classmethod
    def from_cu_seqlens(
        cls,
        cu_seqlens_q: torch.Tensor | Sequence[int],
        cu_seqlens_k: torch.Tensor | Sequence[int],
        *,
        top_k: int,
        block_size: int = 4,
        q_causal_offsets: torch.Tensor | Sequence[int] | None = None,
    ) -> BlockIndexerPlan:
        cu_q = as_boundaries(cu_seqlens_q, name="cu_seqlens_q")
        cu_k = _as_block_prefix(cu_seqlens_k)
        if len(cu_q) != len(cu_k):
            raise ValueError("cu_seqlens_q and cu_seqlens_k must describe the same number of sequences")
        if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
            raise ValueError("block_size must be a positive integer")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 2048:
            raise ValueError("top_k must be an integer in [1, 2048]")
        batch = len(cu_q) - 1
        if cu_q[-1] >= 2**31 or cu_k[-1] >= 2**31:
            raise ValueError("packed query and block prefixes must fit int32")
        offsets = (
            (0,) * batch
            if q_causal_offsets is None
            else _as_nonnegative(q_causal_offsets, entries=batch, name="q_causal_offsets")
        )
        for seq in range(batch):
            q_len = cu_q[seq + 1] - cu_q[seq]
            k_len = cu_k[seq + 1] - cu_k[seq]
            pos = offsets[seq]
            if pos + q_len >= 2**31:
                raise ValueError(f"sequence {seq} causal positions must fit int32")
            required_blocks = (pos + q_len) // block_size
            if k_len < required_blocks:
                raise ValueError(
                    f"sequence {seq} has {k_len} blocks but query geometry requires at least {required_blocks}"
                )
        return cls(
            block_size=block_size,
            top_k=top_k,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            q_causal_offsets=offsets,
        )

    @classmethod
    def from_dsa_plan(cls, plan: DsaSelectionPlan) -> BlockIndexerPlan:
        if not isinstance(plan, DsaSelectionPlan):
            raise TypeError("plan must be a DsaSelectionPlan")
        return cls(
            block_size=plan.block_size,
            top_k=plan.top_k,
            cu_seqlens_q=plan.cu_seqlens_q,
            cu_seqlens_k=plan.cu_seqlens_k,
            q_causal_offsets=plan.q_causal_offsets,
        )

    def build_cta_tiles(self, q_per_cta: int, *, longest_first: bool = True) -> list[tuple[int, int, int, int, int]]:
        """Build ``(q_start, q_count, k_start, k_len, causal_start)`` descriptors per CTA."""

        tiles: list[tuple[int, int, int, int, int, int]] = []
        for seq in range(self.num_sequences):
            q_bos = self.cu_seqlens_q[seq]
            q_len = self.cu_seqlens_q[seq + 1] - q_bos
            k_bos = self.cu_seqlens_k[seq]
            k_len = self.cu_seqlens_k[seq + 1] - k_bos
            off = self.q_causal_offsets[seq]
            for local_q in range(0, q_len, q_per_cta):
                cnt = min(q_per_cta, q_len - local_q)
                causal_start = off + local_q
                max_valid = min(k_len, (causal_start + cnt) // self.block_size)
                tiles.append((max_valid, q_bos + local_q, cnt, k_bos, k_len, causal_start))
        if longest_first:
            tiles.sort(key=lambda item: (-item[0], item[1]))
        return [(qs, qc, ks, kl, cs) for _, qs, qc, ks, kl, cs in tiles]


@dataclass
class BlockIndexerWorkspace:
    """Zero-scratch caller-owned workspace for SM90 fused online block selection.

    Holds only outputs (``block_ids``, ``scores``) and a compact per-CTA tile
    descriptor table (typically < 1.5 MiB even at 1M/CP4). CUDA Graph capture safe.
    """

    plan: BlockIndexerPlan
    device: torch.device
    block_ids: torch.Tensor
    scores: torch.Tensor
    _tile_tables: dict[int, torch.Tensor]

    @classmethod
    def from_plan(cls, plan: BlockIndexerPlan | DsaSelectionPlan, device: torch.device | str) -> BlockIndexerWorkspace:
        if isinstance(plan, DsaSelectionPlan):
            plan = BlockIndexerPlan.from_dsa_plan(plan)
        if not isinstance(plan, BlockIndexerPlan):
            raise TypeError("plan must be a BlockIndexerPlan or DsaSelectionPlan")
        resolved = torch.device(device)
        if resolved.type != "cuda":
            raise ValueError("BlockIndexerWorkspace must be allocated on CUDA")
        return cls(
            plan=plan,
            device=resolved,
            block_ids=torch.empty((plan.total_queries, plan.top_k), dtype=torch.int32, device=resolved),
            scores=torch.empty((plan.total_queries, plan.top_k), dtype=torch.float32, device=resolved),
            _tile_tables={},
        )

    def prepare_tile_table(self, q_per_cta: int) -> torch.Tensor:
        """Pre-materialize CTA tile metadata on device (call before CUDA Graph capture)."""

        table = self._tile_tables.get(q_per_cta)
        if table is None:
            tiles = self.plan.build_cta_tiles(q_per_cta, longest_first=True)
            table = torch.tensor(tiles, dtype=torch.int32, device=self.device).contiguous()
            self._tile_tables[q_per_cta] = table
        return table

    @property
    def metadata_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._tile_tables.values())


@dataclass(frozen=True, slots=True)
class BlockIndexerResult:
    """Selected local block IDs (sorted descending by score, ascending ID tie-break) and FP32 scores."""

    block_ids: torch.Tensor
    scores: torch.Tensor
    plan: BlockIndexerPlan
    mode: str
    reused_from: Hashable | None = None


class BlockSparseIndexCache:
    """Cross-layer block-sparse index cache (GLM-5.3 IndexShare / Tencent Hy4 IndexCache)."""

    def __init__(self) -> None:
        self._entries: dict[Hashable, BlockIndexerResult] = {}

    def get(self, key: Hashable) -> BlockIndexerResult | None:
        return self._entries.get(key)

    def put(self, key: Hashable, result: BlockIndexerResult) -> BlockIndexerResult:
        self._entries[key] = result
        return result

    def share(self, source_key: Hashable, target_key: Hashable) -> BlockIndexerResult:
        entry = self._entries.get(source_key)
        if entry is None:
            raise KeyError(f"IndexCache source key {source_key!r} not found")
        shared = BlockIndexerResult(
            block_ids=entry.block_ids,
            scores=entry.scores,
            plan=entry.plan,
            mode=entry.mode,
            reused_from=source_key,
        )
        self._entries[target_key] = shared
        return shared

    def clear(self) -> None:
        self._entries.clear()

    def __contains__(self, key: Hashable) -> bool:
        return key in self._entries

    def __len__(self) -> int:
        return len(self._entries)


class Sm90BlockIndexerKernel:
    """Pure-Python Hopper SM90a CuTeDSL fused TMA + WGMMA (K @ Q^T) + Online Bitonic Top-K kernel."""

    def __init__(
        self,
        *,
        num_heads: int,
        head_dim: int,
        h_pad: int,
        k_pad: int,
        cand_cap: int,
        bn_q: int,
        q_per_wg: int,
        num_math_wgs: int,
        k_stages: int,
        mode: int,
        has_weights: bool,
        weights_is_bf16: bool,
    ):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.h_pad = h_pad
        self.k_pad = k_pad
        self.cand_cap = cand_cap
        self.bm_k = _BM_K
        self.bn_q = bn_q
        self.q_per_wg = q_per_wg
        self.num_math_wgs = num_math_wgs
        self.k_stages = k_stages
        self.mode = mode
        self.has_weights = has_weights
        self.weights_is_bf16 = weights_is_bf16
        self.q_per_cta = q_per_wg * num_math_wgs
        self.threads_per_cta = (1 + num_math_wgs) * THREADS_PER_WARP_GROUP
        self.math_signaling_threads = 4 * num_math_wgs
        self.shared_storage = None
        self.dynamic_smem_bytes = 0
        self.k_tma_bytes = 0

    @cute.jit
    def __call__(
        self,
        q_in: cute.Tensor,
        k_in: cute.Tensor,
        w_in: cute.Tensor,
        tile_table: cute.Tensor,
        out_ids: cute.Tensor,
        out_scores: cute.Tensor,
        num_tiles: cutlass.Int32,
        total_blocks: cutlass.Int32,
        block_size: cutlass.Int32,
        top_k: cutlass.Int32,
        sm_scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        bf16 = cutlass.BFloat16
        f32 = cutlass.Float32
        i32 = cutlass.Int32
        k_major = cute.nvgpu.OperandMajorMode.K
        row_major = tensor_utils.LayoutEnum.ROW_MAJOR

        # Logical K tensor (total_blocks, D) with unit stride along D (K-major).
        k_gmem_layout = cute.make_layout((total_blocks, self.head_dim), stride=(self.head_dim, 1))
        k_tensor = cute.make_tensor(k_in.iterator, k_gmem_layout)

        # WGMMA: K[BM_K=64, D] @ Q[BN_Q, D]^T -> C[64 blocks, BN_Q (q,h)] (SS, FP32 acc).
        kq_mma = sm90_utils.make_trivial_tiled_mma(
            bf16,
            bf16,
            k_major,
            k_major,
            f32,
            (1, 1, 1),
            (self.bm_k, self.bn_q),
            warpgroup.OperandSource.SMEM,
        )

        # Operand A = K (BM_K=64, D, k_stages), Operand B = Q (BN_Q, D, num_math_wgs).
        k_smem_layout = sm90_utils.make_smem_layout_a(
            row_major,
            (self.bm_k, self.bn_q, self.head_dim),
            bf16,
            self.k_stages,
        )
        q_smem_layout = sm90_utils.make_smem_layout_b(
            row_major,
            (self.bm_k, self.bn_q, self.head_dim),
            bf16,
            self.num_math_wgs,
        )
        k_stage_layout = cute.slice_(k_smem_layout, (None, None, 0))
        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            k_tensor,
            k_stage_layout,
            (self.bm_k, self.head_dim),
        )
        self.k_tma_bytes = cute.size_in_bytes(bf16, k_stage_layout)

        topk_elems = self.num_math_wgs * self.q_per_wg * self.k_pad
        cand_elems = self.num_math_wgs * self.q_per_wg * self.cand_cap
        weight_elems = self.num_math_wgs * self.bn_q
        # Double-buffered warp counts [num_math_wgs, 2, q_per_wg, 4] -> only 1 barrier per K-tile!
        warp_cnt_elems = self.num_math_wgs * 2 * self.q_per_wg * 4
        # Per-WG uniform query state in SMEM (prevents register spilling when q_per_wg is 8..16).
        q_state_elems = self.num_math_wgs * self.q_per_wg

        @cute.struct
        class SharedStorage:
            k_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * self.k_stages]
            weights_smem: cute.struct.Align[cute.struct.MemRange[f32, weight_elems], 16]
            warp_counts: cute.struct.Align[cute.struct.MemRange[i32, warp_cnt_elems], 16]
            q_valid_blks: cute.struct.Align[cute.struct.MemRange[i32, q_state_elems], 16]
            q_taus: cute.struct.Align[cute.struct.MemRange[f32, q_state_elems], 16]
            q_tau_ids: cute.struct.Align[cute.struct.MemRange[i32, q_state_elems], 16]
            q_flushed: cute.struct.Align[cute.struct.MemRange[i32, q_state_elems], 16]
            q: cute.struct.Align[
                cute.struct.MemRange[bf16, cute.cosize(q_smem_layout)],
                SMEM_ALIGNMENT_BYTES,
            ]
            k: cute.struct.Align[
                cute.struct.MemRange[bf16, cute.cosize(k_smem_layout)],
                SMEM_ALIGNMENT_BYTES,
            ]
            top_scores: cute.struct.Align[cute.struct.MemRange[f32, topk_elems], 128]
            top_ids: cute.struct.Align[cute.struct.MemRange[i32, topk_elems], 128]
            cand_scores: cute.struct.Align[cute.struct.MemRange[f32, cand_elems], 128]
            cand_ids: cute.struct.Align[cute.struct.MemRange[i32, cand_elems], 128]

        self.shared_storage = SharedStorage
        self.dynamic_smem_bytes = SharedStorage.size_in_bytes()
        assert self.dynamic_smem_bytes <= SM90_OPTIN_SMEM_LIMIT_BYTES, (
            f"SMEM overflow: {self.dynamic_smem_bytes} > {SM90_OPTIN_SMEM_LIMIT_BYTES}"
        )

        self.kernel(
            q_in,
            w_in,
            tile_table,
            out_ids,
            out_scores,
            block_size,
            top_k,
            sm_scale,
            kq_mma,
            k_tma_atom,
            k_tma_tensor,
            q_smem_layout,
            k_smem_layout,
        ).launch(
            grid=(num_tiles, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=self.dynamic_smem_bytes,
            stream=stream,
        )

    @staticmethod
    @cute.jit
    def _is_better(s1: cutlass.Float32, id1: cutlass.Int32, s2: cutlass.Float32, id2: cutlass.Int32) -> cutlass.Boolean:
        return (s1 > s2) | ((s1 == s2) & (id1 < id2))

    @staticmethod
    @cute.jit
    def _bitonic_cas_cand(
        s_sc: cute.Tensor,
        s_id: cute.Tensor,
        base_off: cutlass.Int32,
        p: cutlass.Int32,
        shift: int,
        stride: int,
        size: int,
    ):
        blk = p >> cutlass.Int32(shift)
        in_blk = p & cutlass.Int32(stride - 1)
        lo = blk * cutlass.Int32(2 * stride) + in_blk
        hi = lo + cutlass.Int32(stride)
        s_lo = s_sc[base_off + lo]
        i_lo = s_id[base_off + lo]
        s_hi = s_sc[base_off + hi]
        i_hi = s_id[base_off + hi]
        want_asc = (lo & cutlass.Int32(size)) == cutlass.Int32(0)
        lo_better = (s_lo > s_hi) | ((s_lo == s_hi) & (i_lo < i_hi))
        do_swap = (want_asc & lo_better) | ((~want_asc) & (~lo_better))
        if do_swap:
            s_sc[base_off + lo] = s_hi
            s_id[base_off + lo] = i_hi
            s_sc[base_off + hi] = s_lo
            s_id[base_off + hi] = i_lo

    @staticmethod
    @cute.jit
    def _bitonic_cas_asc(
        s_sc: cute.Tensor,
        s_id: cute.Tensor,
        base_off: cutlass.Int32,
        p: cutlass.Int32,
        shift: int,
        stride: int,
    ):
        blk = p >> cutlass.Int32(shift)
        in_blk = p & cutlass.Int32(stride - 1)
        lo = blk * cutlass.Int32(2 * stride) + in_blk
        hi = lo + cutlass.Int32(stride)
        s_lo = s_sc[base_off + lo]
        i_lo = s_id[base_off + lo]
        s_hi = s_sc[base_off + hi]
        i_hi = s_id[base_off + hi]
        lo_better = (s_lo > s_hi) | ((s_lo == s_hi) & (i_lo < i_hi))
        if lo_better:
            s_sc[base_off + lo] = s_hi
            s_id[base_off + lo] = i_hi
            s_sc[base_off + hi] = s_lo
            s_id[base_off + hi] = i_lo

    @staticmethod
    @cute.jit
    def _bitonic_cas_desc(
        s_sc: cute.Tensor,
        s_id: cute.Tensor,
        base_off: cutlass.Int32,
        p: cutlass.Int32,
        shift: int,
        stride: int,
    ):
        blk = p >> cutlass.Int32(shift)
        in_blk = p & cutlass.Int32(stride - 1)
        lo = blk * cutlass.Int32(2 * stride) + in_blk
        hi = lo + cutlass.Int32(stride)
        s_lo = s_sc[base_off + lo]
        i_lo = s_id[base_off + lo]
        s_hi = s_sc[base_off + hi]
        i_hi = s_id[base_off + hi]
        hi_better = (s_hi > s_lo) | ((s_hi == s_lo) & (i_hi < i_lo))
        if hi_better:
            s_sc[base_off + lo] = s_hi
            s_id[base_off + lo] = i_hi
            s_sc[base_off + hi] = s_lo
            s_id[base_off + hi] = i_lo

    @staticmethod
    @cute.jit
    def _warp_bitonic_step(
        s: cutlass.Float32,
        idx: cutlass.Int32,
        lane: cutlass.Int32,
        stride: int,
        want_asc: cutlass.Boolean,
    ) -> tuple[cutlass.Float32, cutlass.Int32]:
        ps = cute.arch.shuffle_sync_bfly(s, offset=stride)
        pi = cute.arch.shuffle_sync_bfly(idx, offset=stride)
        is_lo = (lane & cutlass.Int32(stride)) == cutlass.Int32(0)
        keep_better = is_lo ^ want_asc
        partner_better = (ps > s) | ((ps == s) & (pi < idx))
        self_better = (s > ps) | ((s == ps) & (idx < pi))
        take_partner = partner_better if keep_better else self_better
        out_s = ps if take_partner else s
        out_i = pi if take_partner else idx
        return out_s, out_i

    @staticmethod
    @cute.jit
    def _warp_bitonic_sort32(
        s_sc: cute.Tensor,
        s_id: cute.Tensor,
        base_off: cutlass.Int32,
        seg_id: cutlass.Int32,
        lane: cutlass.Int32,
        cand_cnt: cutlass.Int32,
    ):
        neg_inf = cutlass.Float32(_NEG_INF)
        sent_id = cutlass.Int32(_SENTINEL_ID)
        elem_idx = seg_id * cutlass.Int32(32) + lane
        s = s_sc[base_off + elem_idx] if elem_idx < cand_cnt else neg_inf
        i = s_id[base_off + elem_idx] if elem_idx < cand_cnt else sent_id
        # stage 0 (size=2)
        w0 = (lane & cutlass.Int32(2)) == cutlass.Int32(0)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, w0)
        # stage 1 (size=4)
        w1 = (lane & cutlass.Int32(4)) == cutlass.Int32(0)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 2, w1)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, w1)
        # stage 2 (size=8)
        w2 = (lane & cutlass.Int32(8)) == cutlass.Int32(0)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 4, w2)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 2, w2)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, w2)
        # stage 3 (size=16)
        w3 = (lane & cutlass.Int32(16)) == cutlass.Int32(0)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 8, w3)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 4, w3)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 2, w3)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, w3)
        # stage 4 (size=32)
        w4 = (seg_id & cutlass.Int32(1)) == cutlass.Int32(0)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 16, w4)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 8, w4)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 4, w4)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 2, w4)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, w4)
        s_sc[base_off + elem_idx] = s
        s_id[base_off + elem_idx] = i

    @staticmethod
    @cute.jit
    def _warp_bitonic_merge32(
        s_sc: cute.Tensor,
        s_id: cute.Tensor,
        base_off: cutlass.Int32,
        seg_base: cutlass.Int32,
        lane: cutlass.Int32,
        want_asc: cutlass.Boolean,
    ):
        addr = base_off + seg_base + lane
        s = s_sc[addr]
        i = s_id[addr]
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 16, want_asc)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 8, want_asc)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 4, want_asc)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 2, want_asc)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, want_asc)
        s_sc[addr] = s
        s_id[addr] = i

    @staticmethod
    @cute.jit
    def _reg_cas(
        s_lo: cutlass.Float32,
        i_lo: cutlass.Int32,
        s_hi: cutlass.Float32,
        i_hi: cutlass.Int32,
        want_asc: cutlass.Boolean,
    ) -> tuple[cutlass.Float32, cutlass.Int32, cutlass.Float32, cutlass.Int32]:
        lo_better = (s_lo > s_hi) | ((s_lo == s_hi) & (i_lo < i_hi))
        hi_better = (s_hi > s_lo) | ((s_hi == s_lo) & (i_hi < i_lo))
        do_swap = lo_better if want_asc else hi_better
        o_slo = s_hi if do_swap else s_lo
        o_ilo = i_hi if do_swap else i_lo
        o_shi = s_lo if do_swap else s_hi
        o_ihi = i_lo if do_swap else i_hi
        return o_slo, o_ilo, o_shi, o_ihi

    @staticmethod
    @cute.jit
    def _warp_merge32_regs(
        s: cutlass.Float32,
        i: cutlass.Int32,
        lane: cutlass.Int32,
        want_asc: cutlass.Boolean,
    ) -> tuple[cutlass.Float32, cutlass.Int32]:
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 16, want_asc)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 8, want_asc)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 4, want_asc)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 2, want_asc)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, want_asc)
        return s, i

    @staticmethod
    @cute.jit
    def _warp_sort16_regs(
        s: cutlass.Float32,
        i: cutlass.Int32,
        lane: cutlass.Int32,
    ) -> tuple[cutlass.Float32, cutlass.Int32]:
        w0 = (lane & cutlass.Int32(2)) == cutlass.Int32(0)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, w0)
        w1 = (lane & cutlass.Int32(4)) == cutlass.Int32(0)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 2, w1)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, w1)
        w2 = (lane & cutlass.Int32(8)) == cutlass.Int32(0)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 4, w2)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 2, w2)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, w2)
        w3 = (lane & cutlass.Int32(16)) == cutlass.Int32(0)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 8, w3)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 4, w3)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 2, w3)
        s, i = Sm90BlockIndexerKernel._warp_bitonic_step(s, i, lane, 1, w3)
        return s, i

    @staticmethod
    @cute.jit
    def _warp_bitonic_sort128(
        s_sc: cute.Tensor,
        s_id: cute.Tensor,
        base_off: cutlass.Int32,
        seg_id: cutlass.Int32,
        lane: cutlass.Int32,
        cand_cnt: cutlass.Int32,
    ):
        """Sort a 128-element segment across 32 warp lanes (4 elems/lane) with ZERO barriers."""
        neg_inf = cutlass.Float32(_NEG_INF)
        sent_id = cutlass.Int32(_SENTINEL_ID)
        seg_base = seg_id * cutlass.Int32(128)
        e0 = seg_base + lane
        e1 = e0 + cutlass.Int32(32)
        e2 = e0 + cutlass.Int32(64)
        e3 = e0 + cutlass.Int32(96)
        s0 = s_sc[base_off + e0] if e0 < cand_cnt else neg_inf
        i0 = s_id[base_off + e0] if e0 < cand_cnt else sent_id
        s1 = s_sc[base_off + e1] if e1 < cand_cnt else neg_inf
        i1 = s_id[base_off + e1] if e1 < cand_cnt else sent_id
        s2 = s_sc[base_off + e2] if e2 < cand_cnt else neg_inf
        i2 = s_id[base_off + e2] if e2 < cand_cnt else sent_id
        s3 = s_sc[base_off + e3] if e3 < cand_cnt else neg_inf
        i3 = s_id[base_off + e3] if e3 < cand_cnt else sent_id

        # stages 0..3 (size=2,4,8,16)
        s0, i0 = Sm90BlockIndexerKernel._warp_sort16_regs(s0, i0, lane)
        s1, i1 = Sm90BlockIndexerKernel._warp_sort16_regs(s1, i1, lane)
        s2, i2 = Sm90BlockIndexerKernel._warp_sort16_regs(s2, i2, lane)
        s3, i3 = Sm90BlockIndexerKernel._warp_sort16_regs(s3, i3, lane)

        # stage 4 (size=32): [0..31] asc, [32..63] desc, [64..95] asc, [96..127] desc
        t_true = cutlass.Boolean(True)
        t_false = cutlass.Boolean(False)
        s0, i0 = Sm90BlockIndexerKernel._warp_merge32_regs(s0, i0, lane, t_true)
        s1, i1 = Sm90BlockIndexerKernel._warp_merge32_regs(s1, i1, lane, t_false)
        s2, i2 = Sm90BlockIndexerKernel._warp_merge32_regs(s2, i2, lane, t_true)
        s3, i3 = Sm90BlockIndexerKernel._warp_merge32_regs(s3, i3, lane, t_false)

        # stage 5 (size=64): [0..63] asc, [64..127] desc (stride=32 is local register CAS!)
        s0, i0, s1, i1 = Sm90BlockIndexerKernel._reg_cas(s0, i0, s1, i1, t_true)
        s2, i2, s3, i3 = Sm90BlockIndexerKernel._reg_cas(s2, i2, s3, i3, t_false)
        s0, i0 = Sm90BlockIndexerKernel._warp_merge32_regs(s0, i0, lane, t_true)
        s1, i1 = Sm90BlockIndexerKernel._warp_merge32_regs(s1, i1, lane, t_true)
        s2, i2 = Sm90BlockIndexerKernel._warp_merge32_regs(s2, i2, lane, t_false)
        s3, i3 = Sm90BlockIndexerKernel._warp_merge32_regs(s3, i3, lane, t_false)

        # stage 6 (size=128): direction determined by (seg_id & 1) == 0 (stride=64,32 local!)
        w6 = (seg_id & cutlass.Int32(1)) == cutlass.Int32(0)
        s0, i0, s2, i2 = Sm90BlockIndexerKernel._reg_cas(s0, i0, s2, i2, w6)
        s1, i1, s3, i3 = Sm90BlockIndexerKernel._reg_cas(s1, i1, s3, i3, w6)
        s0, i0, s1, i1 = Sm90BlockIndexerKernel._reg_cas(s0, i0, s1, i1, w6)
        s2, i2, s3, i3 = Sm90BlockIndexerKernel._reg_cas(s2, i2, s3, i3, w6)
        s0, i0 = Sm90BlockIndexerKernel._warp_merge32_regs(s0, i0, lane, w6)
        s1, i1 = Sm90BlockIndexerKernel._warp_merge32_regs(s1, i1, lane, w6)
        s2, i2 = Sm90BlockIndexerKernel._warp_merge32_regs(s2, i2, lane, w6)
        s3, i3 = Sm90BlockIndexerKernel._warp_merge32_regs(s3, i3, lane, w6)

        s_sc[base_off + e0] = s0
        s_id[base_off + e0] = i0
        s_sc[base_off + e1] = s1
        s_id[base_off + e1] = i1
        s_sc[base_off + e2] = s2
        s_id[base_off + e2] = i2
        s_sc[base_off + e3] = s3
        s_id[base_off + e3] = i3

    @staticmethod
    @cute.jit
    def _warp_bitonic_merge128(
        s_sc: cute.Tensor,
        s_id: cute.Tensor,
        base_off: cutlass.Int32,
        seg_base: cutlass.Int32,
        lane: cutlass.Int32,
        want_asc: cutlass.Boolean,
    ):
        """Merge strides 64, 32, 16, 8, 4, 2, 1 in warp registers (ZERO barriers!)."""
        e0 = seg_base + lane
        e1 = e0 + cutlass.Int32(32)
        e2 = e0 + cutlass.Int32(64)
        e3 = e0 + cutlass.Int32(96)
        s0, i0 = s_sc[base_off + e0], s_id[base_off + e0]
        s1, i1 = s_sc[base_off + e1], s_id[base_off + e1]
        s2, i2 = s_sc[base_off + e2], s_id[base_off + e2]
        s3, i3 = s_sc[base_off + e3], s_id[base_off + e3]

        s0, i0, s2, i2 = Sm90BlockIndexerKernel._reg_cas(s0, i0, s2, i2, want_asc)
        s1, i1, s3, i3 = Sm90BlockIndexerKernel._reg_cas(s1, i1, s3, i3, want_asc)
        s0, i0, s1, i1 = Sm90BlockIndexerKernel._reg_cas(s0, i0, s1, i1, want_asc)
        s2, i2, s3, i3 = Sm90BlockIndexerKernel._reg_cas(s2, i2, s3, i3, want_asc)
        s0, i0 = Sm90BlockIndexerKernel._warp_merge32_regs(s0, i0, lane, want_asc)
        s1, i1 = Sm90BlockIndexerKernel._warp_merge32_regs(s1, i1, lane, want_asc)
        s2, i2 = Sm90BlockIndexerKernel._warp_merge32_regs(s2, i2, lane, want_asc)
        s3, i3 = Sm90BlockIndexerKernel._warp_merge32_regs(s3, i3, lane, want_asc)

        s_sc[base_off + e0] = s0
        s_id[base_off + e0] = i0
        s_sc[base_off + e1] = s1
        s_id[base_off + e1] = i1
        s_sc[base_off + e2] = s2
        s_id[base_off + e2] = i2
        s_sc[base_off + e3] = s3
        s_id[base_off + e3] = i3

    @cute.jit
    def _flush_topk_wg(
        self,
        wg_tidx: cutlass.Int32,
        wg_warp: cutlass.Int32,
        lane: cutlass.Int32,
        wg_bar: pipeline.NamedBarrier,
        s_top_sc: cute.Tensor,
        s_top_id: cute.Tensor,
        s_cand_sc: cute.Tensor,
        s_cand_id: cute.Tensor,
        top_off: cutlass.Int32,
        cand_off: cutlass.Int32,
        cand_cnt: cutlass.Int32,
        is_first_flush: cutlass.Boolean,
    ):
        """128-element warp-register Batcher Bitonic sort + merge (8-11 barriers for P=512)."""

        P = self.k_pad
        C = self.cand_cap
        log_p = P.bit_length() - 1
        log_c = C.bit_length() - 1
        half_p = P // 2
        half_c = C // 2
        elems_per_thr_c = (C + THREADS_PER_WARP_GROUP - 1) // THREADS_PER_WARP_GROUP
        pairs_per_thr_p = (half_p + THREADS_PER_WARP_GROUP - 1) // THREADS_PER_WARP_GROUP
        pairs_per_thr_c = (half_c + THREADS_PER_WARP_GROUP - 1) // THREADS_PER_WARP_GROUP

        # Ensure all prior candidate writes from this WG are visible before warp-register load.
        wg_bar.sync()

        # 1 + 2. Sort cand[0..C-1] ascending (worst at 0, best at C-1).
        # Use 128-elem/warp sort only when C >= 512 (so all 4 warps in the WG stay 100% busy);
        # for C in (64, 128, 256), 32-elem/warp sort saturates all 4 warps!
        if cutlass.const_expr(C >= 512):
            num_segs_c128 = C // 128
            segs_pw_c128 = (num_segs_c128 + 3) // 4
            for seg_step in cutlass.range_constexpr(segs_pw_c128):
                seg_id = cutlass.Int32(seg_step * 4) + wg_warp
                self._warp_bitonic_sort128(s_cand_sc, s_cand_id, cand_off, seg_id, lane, cand_cnt)
            wg_bar.sync()

            for stage in cutlass.range_constexpr(7, log_c):
                size = 1 << (stage + 1)
                for substage in cutlass.range_constexpr(stage - 6):
                    shift = stage - substage
                    stride = 1 << shift
                    for rep in cutlass.range_constexpr(pairs_per_thr_c):
                        p = cutlass.Int32(rep * THREADS_PER_WARP_GROUP) + wg_tidx
                        self._bitonic_cas_cand(s_cand_sc, s_cand_id, cand_off, p, shift, stride, size)
                    wg_bar.sync()

                for seg_step in cutlass.range_constexpr(segs_pw_c128):
                    seg_id = cutlass.Int32(seg_step * 4) + wg_warp
                    want_asc = ((seg_id * cutlass.Int32(128)) & cutlass.Int32(size)) == cutlass.Int32(0)
                    self._warp_bitonic_merge128(
                        s_cand_sc, s_cand_id, cand_off, seg_id * cutlass.Int32(128), lane, want_asc
                    )
                wg_bar.sync()
        else:
            num_segs_c32 = C // 32
            segs_pw_c32 = (num_segs_c32 + 3) // 4
            for seg_step in cutlass.range_constexpr(segs_pw_c32):
                seg_id = cutlass.Int32(seg_step * 4) + wg_warp
                if cutlass.const_expr(num_segs_c32 < 4):
                    if seg_id < cutlass.Int32(num_segs_c32):
                        self._warp_bitonic_sort32(s_cand_sc, s_cand_id, cand_off, seg_id, lane, cand_cnt)
                else:
                    self._warp_bitonic_sort32(s_cand_sc, s_cand_id, cand_off, seg_id, lane, cand_cnt)
            wg_bar.sync()

            for stage in cutlass.range_constexpr(5, log_c):
                size = 1 << (stage + 1)
                for substage in cutlass.range_constexpr(stage - 4):
                    shift = stage - substage
                    stride = 1 << shift
                    for rep in cutlass.range_constexpr(pairs_per_thr_c):
                        p = cutlass.Int32(rep * THREADS_PER_WARP_GROUP) + wg_tidx
                        if cutlass.const_expr(half_c < THREADS_PER_WARP_GROUP):
                            if p < cutlass.Int32(half_c):
                                self._bitonic_cas_cand(s_cand_sc, s_cand_id, cand_off, p, shift, stride, size)
                        else:
                            self._bitonic_cas_cand(s_cand_sc, s_cand_id, cand_off, p, shift, stride, size)
                    wg_bar.sync()

                for seg_step in cutlass.range_constexpr(segs_pw_c32):
                    seg_id = cutlass.Int32(seg_step * 4) + wg_warp
                    want_asc = ((seg_id * cutlass.Int32(32)) & cutlass.Int32(size)) == cutlass.Int32(0)
                    if cutlass.const_expr(num_segs_c32 < 4):
                        if seg_id < cutlass.Int32(num_segs_c32):
                            self._warp_bitonic_merge32(
                                s_cand_sc, s_cand_id, cand_off, seg_id * cutlass.Int32(32), lane, want_asc
                            )
                    else:
                        self._warp_bitonic_merge32(
                            s_cand_sc, s_cand_id, cand_off, seg_id * cutlass.Int32(32), lane, want_asc
                        )
                wg_bar.sync()

        # Fast path on first flush: reverse ascending cand[0..C-1] into s_top[0..C-1] (0 merge work!).
        if is_first_flush:
            for step in cutlass.range_constexpr(elems_per_thr_c):
                idx = cutlass.Int32(step * THREADS_PER_WARP_GROUP) + wg_tidx
                rev = cutlass.Int32(C - 1) - idx
                if cutlass.const_expr(C < THREADS_PER_WARP_GROUP):
                    if idx < cutlass.Int32(C):
                        s_top_sc[top_off + idx] = s_cand_sc[cand_off + rev]
                        s_top_id[top_off + idx] = s_cand_id[cand_off + rev]
                else:
                    s_top_sc[top_off + idx] = s_cand_sc[cand_off + rev]
                    s_top_id[top_off + idx] = s_cand_id[cand_off + rev]
            wg_bar.sync()
        else:
            # 3. Pointwise max of bottom C slots of descending top[P-C..P-1] with ascending cand[0..C-1].
            tail_off = top_off + cutlass.Int32(P - C)
            for step in cutlass.range_constexpr(elems_per_thr_c):
                idx = cutlass.Int32(step * THREADS_PER_WARP_GROUP) + wg_tidx
                if cutlass.const_expr(C < THREADS_PER_WARP_GROUP):
                    if idx < cutlass.Int32(C):
                        ts = s_top_sc[tail_off + idx]
                        ti = s_top_id[tail_off + idx]
                        cs = s_cand_sc[cand_off + idx]
                        ci = s_cand_id[cand_off + idx]
                        if self._is_better(cs, ci, ts, ti):
                            s_top_sc[tail_off + idx] = cs
                            s_top_id[tail_off + idx] = ci
                else:
                    ts = s_top_sc[tail_off + idx]
                    ti = s_top_id[tail_off + idx]
                    cs = s_cand_sc[cand_off + idx]
                    ci = s_cand_id[cand_off + idx]
                    if self._is_better(cs, ci, ts, ti):
                        s_top_sc[tail_off + idx] = cs
                        s_top_id[tail_off + idx] = ci
            wg_bar.sync()

            # 3b. When C < P, sort tail top[P-C..P-1] ascending so top[0..P-1] is cyclic bitonic.
            if cutlass.const_expr(C < P):
                want_asc_tail = cutlass.Boolean(True)
                if cutlass.const_expr(C >= 512):
                    num_segs_c128 = C // 128
                    segs_pw_c128 = (num_segs_c128 + 3) // 4
                    for mstage in cutlass.range_constexpr(log_c - 7):
                        shift = log_c - 1 - mstage
                        stride = 1 << shift
                        for rep in cutlass.range_constexpr(pairs_per_thr_c):
                            p = cutlass.Int32(rep * THREADS_PER_WARP_GROUP) + wg_tidx
                            self._bitonic_cas_asc(s_top_sc, s_top_id, tail_off, p, shift, stride)
                        wg_bar.sync()
                    for seg_step in cutlass.range_constexpr(segs_pw_c128):
                        seg_id = cutlass.Int32(seg_step * 4) + wg_warp
                        self._warp_bitonic_merge128(
                            s_top_sc, s_top_id, tail_off, seg_id * cutlass.Int32(128), lane, want_asc_tail
                        )
                    wg_bar.sync()
                else:
                    num_segs_c32 = C // 32
                    segs_pw_c32 = (num_segs_c32 + 3) // 4
                    for mstage in cutlass.range_constexpr(log_c - 5):
                        shift = log_c - 1 - mstage
                        stride = 1 << shift
                        for rep in cutlass.range_constexpr(pairs_per_thr_c):
                            p = cutlass.Int32(rep * THREADS_PER_WARP_GROUP) + wg_tidx
                            if cutlass.const_expr(half_c < THREADS_PER_WARP_GROUP):
                                if p < cutlass.Int32(half_c):
                                    self._bitonic_cas_asc(s_top_sc, s_top_id, tail_off, p, shift, stride)
                            else:
                                self._bitonic_cas_asc(s_top_sc, s_top_id, tail_off, p, shift, stride)
                        wg_bar.sync()
                    for seg_step in cutlass.range_constexpr(segs_pw_c32):
                        seg_id = cutlass.Int32(seg_step * 4) + wg_warp
                        if cutlass.const_expr(num_segs_c32 < 4):
                            if seg_id < cutlass.Int32(num_segs_c32):
                                self._warp_bitonic_merge32(
                                    s_top_sc, s_top_id, tail_off, seg_id * cutlass.Int32(32), lane, want_asc_tail
                                )
                        else:
                            self._warp_bitonic_merge32(
                                s_top_sc, s_top_id, tail_off, seg_id * cutlass.Int32(32), lane, want_asc_tail
                            )
                    wg_bar.sync()

            # 4. Descending bitonic merge on top[0..P-1]: 128-elem/warp for P>=512, 32-elem/warp for P<=256.
            want_desc = cutlass.Boolean(False)
            if cutlass.const_expr(P >= 512):
                num_segs_p128 = P // 128
                segs_pw_p128 = (num_segs_p128 + 3) // 4
                for mstage in cutlass.range_constexpr(log_p - 7):
                    shift = log_p - 1 - mstage
                    stride = 1 << shift
                    for rep in cutlass.range_constexpr(pairs_per_thr_p):
                        p = cutlass.Int32(rep * THREADS_PER_WARP_GROUP) + wg_tidx
                        self._bitonic_cas_desc(s_top_sc, s_top_id, top_off, p, shift, stride)
                    wg_bar.sync()
                for seg_step in cutlass.range_constexpr(segs_pw_p128):
                    seg_id = cutlass.Int32(seg_step * 4) + wg_warp
                    self._warp_bitonic_merge128(
                        s_top_sc, s_top_id, top_off, seg_id * cutlass.Int32(128), lane, want_desc
                    )
                wg_bar.sync()
            else:
                num_segs_p32 = P // 32
                segs_pw_p32 = (num_segs_p32 + 3) // 4
                for mstage in cutlass.range_constexpr(log_p - 5):
                    shift = log_p - 1 - mstage
                    stride = 1 << shift
                    for rep in cutlass.range_constexpr(pairs_per_thr_p):
                        p = cutlass.Int32(rep * THREADS_PER_WARP_GROUP) + wg_tidx
                        if cutlass.const_expr(half_p < THREADS_PER_WARP_GROUP):
                            if p < cutlass.Int32(half_p):
                                self._bitonic_cas_desc(s_top_sc, s_top_id, top_off, p, shift, stride)
                        else:
                            self._bitonic_cas_desc(s_top_sc, s_top_id, top_off, p, shift, stride)
                    wg_bar.sync()
                for seg_step in cutlass.range_constexpr(segs_pw_p32):
                    seg_id = cutlass.Int32(seg_step * 4) + wg_warp
                    if cutlass.const_expr(num_segs_p32 < 4):
                        if seg_id < cutlass.Int32(num_segs_p32):
                            self._warp_bitonic_merge32(
                                s_top_sc, s_top_id, top_off, seg_id * cutlass.Int32(32), lane, want_desc
                            )
                    else:
                        self._warp_bitonic_merge32(
                            s_top_sc, s_top_id, top_off, seg_id * cutlass.Int32(32), lane, want_desc
                        )
                wg_bar.sync()

    @cute.jit
    def _consume_tile_acc(
        self,
        acc: cute.Tensor,
        kt: cutlass.Int32,
        math_wg: cutlass.Int32,
        wg_tidx: cutlass.Int32,
        wg_warp: cutlass.Int32,
        lane: cutlass.Int32,
        group_id: cutlass.Int32,
        tid_in_grp: cutlass.Int32,
        b_loc_01: cutlass.Int32,
        b_loc_23: cutlass.Int32,
        q_wg_count: cutlass.Int32,
        wg_topk_base: cutlass.Int32,
        wg_cand_base: cutlass.Int32,
        q_state_base: cutlass.Int32,
        top_k: cutlass.Int32,
        sm_scale: cutlass.Float32,
        scale_in_w: cutlass.Boolean,
        wg_bar: pipeline.NamedBarrier,
        w_regs: cute.Tensor,
        cand_cnts: cute.Tensor,
        q_scores: cute.Tensor,
        q_loffs: cute.Tensor,
        s_warp_cnt: cute.Tensor,
        s_q_valid: cute.Tensor,
        s_q_tau: cute.Tensor,
        s_q_tau_id: cute.Tensor,
        s_q_flushed: cute.Tensor,
        s_top_sc: cute.Tensor,
        s_top_id: cute.Tensor,
        s_cand_sc: cute.Tensor,
        s_cand_id: cute.Tensor,
    ):
        zero_f32 = cutlass.Float32(0.0)
        b_tile_base = kt * cutlass.Int32(self.bm_k)
        parity = kt & cutlass.Int32(1)
        wc_base = (math_wg * cutlass.Int32(2) + parity) * cutlass.Int32(self.q_per_wg * 4)
        q_keep_mask = cutlass.Int32(0)

        # Pure-register head reduction + warp ballot (ZERO s_reduce SMEM, 2-4 shuffles total!).
        for ql in cutlass.range_constexpr(self.q_per_wg):
            if cutlass.Int32(ql) < q_wg_count:
                if cutlass.const_expr(self.h_pad >= 8):
                    no_per_q = self.h_pad // 8
                    no_start = ql * no_per_q
                    s0 = zero_f32
                    s1 = zero_f32
                    for r in cutlass.range_constexpr(no_per_q):
                        no_i = no_start + r
                        for ni in cutlass.range_constexpr(2):
                            v0 = acc[((ni, 0, no_i), 0, 0)]
                            v1 = acc[((ni, 1, no_i), 0, 0)]
                            if cutlass.const_expr(self.mode == MODE_DSA):
                                if ~scale_in_w:
                                    v0 = v0 * sm_scale
                                    v1 = v1 * sm_scale
                                v0 = _fmax_f32(v0, zero_f32)
                                v1 = _fmax_f32(v1, zero_f32)
                            w_c = w_regs[no_i * 2 + ni]
                            s0 = s0 + v0 * w_c
                            s1 = s1 + v1 * w_c
                    s0 = s0 + cute.arch.shuffle_sync_bfly(s0, offset=1)
                    s0 = s0 + cute.arch.shuffle_sync_bfly(s0, offset=2)
                    s1 = s1 + cute.arch.shuffle_sync_bfly(s1, offset=1)
                    s1 = s1 + cute.arch.shuffle_sync_bfly(s1, offset=2)
                    sc = s0 if tid_in_grp == cutlass.Int32(0) else s1
                    is_owner = tid_in_grp < cutlass.Int32(2)
                    b_id = b_tile_base + b_loc_01
                elif cutlass.const_expr(self.h_pad == 4):
                    no_i = ql // 2
                    s0 = zero_f32
                    s1 = zero_f32
                    for ni in cutlass.range_constexpr(2):
                        v0 = acc[((ni, 0, no_i), 0, 0)]
                        v1 = acc[((ni, 1, no_i), 0, 0)]
                        if cutlass.const_expr(self.mode == MODE_DSA):
                            if ~scale_in_w:
                                v0 = v0 * sm_scale
                                v1 = v1 * sm_scale
                            v0 = _fmax_f32(v0, zero_f32)
                            v1 = _fmax_f32(v1, zero_f32)
                        w_c = w_regs[no_i * 2 + ni]
                        s0 = s0 + v0 * w_c
                        s1 = s1 + v1 * w_c
                    s0 = s0 + cute.arch.shuffle_sync_bfly(s0, offset=1)
                    s1 = s1 + cute.arch.shuffle_sync_bfly(s1, offset=1)
                    if cutlass.const_expr((ql & 1) == 0):
                        sc = s0 if tid_in_grp == cutlass.Int32(0) else s1
                        is_owner = tid_in_grp < cutlass.Int32(2)
                        b_id = b_tile_base + b_loc_01
                    else:
                        sc = s0 if tid_in_grp == cutlass.Int32(2) else s1
                        is_owner = tid_in_grp >= cutlass.Int32(2)
                        b_id = b_tile_base + b_loc_23
                elif cutlass.const_expr(self.h_pad == 2):
                    no_i = ql // 4
                    src_tid = ql & 3
                    s0 = zero_f32
                    s1 = zero_f32
                    for ni in cutlass.range_constexpr(2):
                        v0 = acc[((ni, 0, no_i), 0, 0)]
                        v1 = acc[((ni, 1, no_i), 0, 0)]
                        if cutlass.const_expr(self.mode == MODE_DSA):
                            if ~scale_in_w:
                                v0 = v0 * sm_scale
                                v1 = v1 * sm_scale
                            v0 = _fmax_f32(v0, zero_f32)
                            v1 = _fmax_f32(v1, zero_f32)
                        w_c = w_regs[no_i * 2 + ni]
                        s0 = s0 + v0 * w_c
                        s1 = s1 + v1 * w_c
                    src_lane = group_id * cutlass.Int32(4) + cutlass.Int32(src_tid)
                    s0 = cute.arch.shuffle_sync(s0, src_lane)
                    s1 = cute.arch.shuffle_sync(s1, src_lane)
                    sc = s0 if tid_in_grp == cutlass.Int32(0) else s1
                    is_owner = tid_in_grp < cutlass.Int32(2)
                    b_id = b_tile_base + b_loc_01
                else:
                    # h_pad == 1
                    no_i = ql // 8
                    src_tid = (ql >> 1) & 3
                    ni = ql & 1
                    v0 = acc[((ni, 0, no_i), 0, 0)]
                    v1 = acc[((ni, 1, no_i), 0, 0)]
                    if cutlass.const_expr(self.mode == MODE_DSA):
                        if ~scale_in_w:
                            v0 = v0 * sm_scale
                            v1 = v1 * sm_scale
                        v0 = _fmax_f32(v0, zero_f32)
                        v1 = _fmax_f32(v1, zero_f32)
                    w_c = w_regs[no_i * 2 + ni]
                    s0 = v0 * w_c
                    s1 = v1 * w_c
                    src_lane = group_id * cutlass.Int32(4) + cutlass.Int32(src_tid)
                    s0 = cute.arch.shuffle_sync(s0, src_lane)
                    s1 = cute.arch.shuffle_sync(s1, src_lane)
                    sc = s0 if tid_in_grp == cutlass.Int32(0) else s1
                    is_owner = tid_in_grp < cutlass.Int32(2)
                    b_id = b_tile_base + b_loc_01

                q_scores[ql] = sc
                qs_slot = q_state_base + cutlass.Int32(ql)
                vb = s_q_valid[qs_slot]
                tau_cur = s_q_tau[qs_slot]
                tau_id_cur = s_q_tau_id[qs_slot]
                keep_b = is_owner & (b_id < vb) & self._is_better(sc, b_id, tau_cur, tau_id_cur)
                ballot = cute.arch.vote_ballot_sync(keep_b)
                w_cnt = cute.arch.popc(ballot)
                q_loffs[ql] = cute.arch.popc(ballot & cute.arch.lanemask_lt())
                if keep_b:
                    q_keep_mask = q_keep_mask | cutlass.Int32(1 << ql)
                if lane == cutlass.Int32(0):
                    s_warp_cnt[wc_base + cutlass.Int32(ql * 4) + wg_warp] = w_cnt

        # ONLY ONE BARRIER PER K-TILE (double-buffered warp_counts prevents WAR race!).
        wg_bar.sync()

        for ql in cutlass.range_constexpr(self.q_per_wg):
            if cutlass.Int32(ql) < q_wg_count:
                wc_q = wc_base + cutlass.Int32(ql * 4)
                c0 = s_warp_cnt[wc_q + cutlass.Int32(0)]
                c1 = s_warp_cnt[wc_q + cutlass.Int32(1)]
                c2 = s_warp_cnt[wc_q + cutlass.Int32(2)]
                c3 = s_warp_cnt[wc_q + cutlass.Int32(3)]
                total_new = c0 + c1 + c2 + c3
                if total_new > cutlass.Int32(0):
                    w_prefix = cutlass.Int32(0)
                    if wg_warp == cutlass.Int32(1):
                        w_prefix = c0
                    elif wg_warp == cutlass.Int32(2):
                        w_prefix = c0 + c1
                    elif wg_warp == cutlass.Int32(3):
                        w_prefix = c0 + c1 + c2

                    qs_slot = q_state_base + cutlass.Int32(ql)
                    cur_cand = cand_cnts[ql]
                    top_off = wg_topk_base + cutlass.Int32(ql * self.k_pad)
                    cand_off = wg_cand_base + cutlass.Int32(ql * self.cand_cap)
                    if cur_cand + total_new > cutlass.Int32(self.cand_cap):
                        first_fl = s_q_flushed[qs_slot] == cutlass.Int32(0)
                        self._flush_topk_wg(
                            wg_tidx,
                            wg_warp,
                            lane,
                            wg_bar,
                            s_top_sc,
                            s_top_id,
                            s_cand_sc,
                            s_cand_id,
                            top_off,
                            cand_off,
                            cur_cand,
                            first_fl,
                        )
                        cur_cand = cutlass.Int32(0)
                        if wg_tidx == cutlass.Int32(0):
                            s_q_tau[qs_slot] = s_top_sc[top_off + top_k - cutlass.Int32(1)]
                            s_q_tau_id[qs_slot] = s_top_id[top_off + top_k - cutlass.Int32(1)]
                            s_q_flushed[qs_slot] = cutlass.Int32(1)
                        wg_bar.sync()

                    if (q_keep_mask & cutlass.Int32(1 << ql)) != cutlass.Int32(0):
                        b_loc_out = b_loc_23 if (cutlass.const_expr(self.h_pad == 4 and (ql & 1) == 1)) else b_loc_01
                        dst = cand_off + cur_cand + w_prefix + q_loffs[ql]
                        s_cand_sc[dst] = q_scores[ql]
                        s_cand_id[dst] = b_tile_base + b_loc_out
                    cand_cnts[ql] = cur_cand + total_new

    @cute.kernel
    def kernel(
        self,
        q_in: cute.Tensor,
        w_in: cute.Tensor,
        tile_table: cute.Tensor,
        out_ids: cute.Tensor,
        out_scores: cute.Tensor,
        block_size: cutlass.Int32,
        top_k: cutlass.Int32,
        sm_scale: cutlass.Float32,
        kq_mma: cute.TiledMma,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        q_smem_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = cute.arch.make_warp_uniform(tidx // cutlass.Int32(THREADS_PER_WARP_GROUP))

        smem = cutlass_memory.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        s_q = storage.q.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
        s_k = storage.k.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        s_weights = storage.weights_smem.get_tensor(cute.make_layout((self.num_math_wgs * self.bn_q,)))
        s_warp_cnt = storage.warp_counts.get_tensor(cute.make_layout((self.num_math_wgs * 2 * self.q_per_wg * 4,)))
        q_state_elems = self.num_math_wgs * self.q_per_wg
        s_q_valid = storage.q_valid_blks.get_tensor(cute.make_layout((q_state_elems,)))
        s_q_tau = storage.q_taus.get_tensor(cute.make_layout((q_state_elems,)))
        s_q_tau_id = storage.q_tau_ids.get_tensor(cute.make_layout((q_state_elems,)))
        s_q_flushed = storage.q_flushed.get_tensor(cute.make_layout((q_state_elems,)))
        topk_elems = self.num_math_wgs * self.q_per_wg * self.k_pad
        cand_elems = self.num_math_wgs * self.q_per_wg * self.cand_cap
        s_top_sc = storage.top_scores.get_tensor(cute.make_layout((topk_elems,)))
        s_top_id = storage.top_ids.get_tensor(cute.make_layout((topk_elems,)))
        s_cand_sc = storage.cand_scores.get_tensor(cute.make_layout((cand_elems,)))
        s_cand_id = storage.cand_ids.get_tensor(cute.make_layout((cand_elems,)))

        # Unpack CTA tile descriptor: (q_start, q_count, k_start, k_len, causal_start)
        q_cta_start = tile_table[cta_idx, cutlass.Int32(0)]
        q_cta_count = tile_table[cta_idx, cutlass.Int32(1)]
        k_seq_start = tile_table[cta_idx, cutlass.Int32(2)]
        k_seq_len = tile_table[cta_idx, cutlass.Int32(3)]
        causal_cta_start = tile_table[cta_idx, cutlass.Int32(4)]

        max_causal_pos = causal_cta_start + q_cta_count - cutlass.Int32(1)
        max_valid_blocks = (max_causal_pos + cutlass.Int32(1)) // block_size
        if max_valid_blocks > k_seq_len:
            max_valid_blocks = k_seq_len
        num_k_tiles = (max_valid_blocks + cutlass.Int32(self.bm_k - 1)) // cutlass.Int32(self.bm_k)

        # TMA K pipeline setup (shared by all math warpgroups).
        k_prod_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        k_cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.math_signaling_threads)
        k_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.k_mbarriers.data_ptr(),
            num_stages=self.k_stages,
            producer_group=k_prod_group,
            consumer_group=k_cons_group,
            tx_count=self.k_tma_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            tidx=tidx,
            defer_sync=False,
        )
        k_producer, k_consumer = k_pipeline.make_participants()

        k_seq_tensor = cute.domain_offset((k_seq_start, cutlass.Int32(0)), k_tma_tensor)
        tiled_k = cute.local_tile(k_seq_tensor, (self.bm_k, self.head_dim), (None, None))
        k_smem_part, k_gmem_part = cpasync.tma_partition(
            k_tma_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(s_k, 0, 2),
            cute.group_modes(tiled_k, 0, 2),
        )

        if cutlass.const_expr(self.num_math_wgs == 2):
            if wg_idx == cutlass.Int32(0):
                cute.arch.setmaxregister_decrease(40)
            else:
                cute.arch.setmaxregister_increase(232)

        if wg_idx == cutlass.Int32(0):
            if warp_idx == cutlass.Int32(0):
                for kt in cutlass.range(num_k_tiles, unroll=1):
                    handle = k_producer.acquire_and_advance()
                    cute.copy(
                        k_tma_atom,
                        k_gmem_part[(None, kt, 0)],
                        k_smem_part[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                    )
                    handle.commit()
        else:
            math_wg = wg_idx - cutlass.Int32(1)
            wg_tidx = tidx - wg_idx * cutlass.Int32(THREADS_PER_WARP_GROUP)
            wg_warp = wg_tidx >> cutlass.Int32(5)
            lane = wg_tidx & cutlass.Int32(31)
            group_id = lane >> cutlass.Int32(2)  # 0..7
            tid_in_grp = lane & cutlass.Int32(3)  # 0..3

            wg_bar = pipeline.NamedBarrier(
                barrier_id=cutlass.Int32(1) + math_wg,
                num_threads=THREADS_PER_WARP_GROUP,
            )

            q_wg_offset = math_wg * cutlass.Int32(self.q_per_wg)
            q_wg_start = q_cta_start + q_wg_offset
            q_wg_count = q_cta_count - q_wg_offset
            if q_wg_count < cutlass.Int32(0):
                q_wg_count = cutlass.Int32(0)
            if q_wg_count > cutlass.Int32(self.q_per_wg):
                q_wg_count = cutlass.Int32(self.q_per_wg)

            if q_wg_count == cutlass.Int32(0):
                for _ in cutlass.range(num_k_tiles, unroll=1):
                    kh = k_consumer.wait_and_advance()
                    kh.release()
            else:
                # 1. Load Q[BN_Q, D] once into swizzled SMEM with 100% coalesced 16-thread-per-row loads!
                s_q_wg = s_q[(None, None, math_wg)]
                zero_bf16 = cutlass.BFloat16(0.0)
                thr_row = wg_tidx >> cutlass.Int32(4)  # 0..7
                thr_d = wg_tidx & cutlass.Int32(15)  # 0..15 (consecutive 16 BF16s = 32B sector!)
                elems_d = self.head_dim // 16
                for r_step in cutlass.range_constexpr(self.bn_q // 8):
                    n_row = cutlass.Int32(r_step * 8) + thr_row
                    q_loc_load = n_row // cutlass.Int32(self.h_pad)
                    h_load = n_row - q_loc_load * cutlass.Int32(self.h_pad)
                    valid_q_row = (q_loc_load < q_wg_count) & (h_load < cutlass.Int32(self.num_heads))
                    q_glob_load = q_wg_start + q_loc_load
                    if valid_q_row:
                        for di in cutlass.range_constexpr(elems_d):
                            d_idx = cutlass.Int32(di * 16) + thr_d
                            s_q_wg[n_row, d_idx] = q_in[q_glob_load, h_load, d_idx]
                    else:
                        for di in cutlass.range_constexpr(elems_d):
                            d_idx = cutlass.Int32(di * 16) + thr_d
                            s_q_wg[n_row, d_idx] = zero_bf16

                scale_in_w = (cutlass.const_expr(self.mode == MODE_MSA)) | (sm_scale >= cutlass.Float32(0.0))

                # Load weights[BN_Q] into SMEM, folding sm_scale when exact.
                w_base = math_wg * cutlass.Int32(self.bn_q)
                if wg_tidx < cutlass.Int32(self.bn_q):
                    ql_w = wg_tidx // cutlass.Int32(self.h_pad)
                    h_w = wg_tidx - ql_w * cutlass.Int32(self.h_pad)
                    w_val = cutlass.Float32(0.0)
                    if (ql_w < q_wg_count) & (h_w < cutlass.Int32(self.num_heads)):
                        if cutlass.const_expr(self.has_weights):
                            w_val = cutlass.Float32(w_in[q_wg_start + ql_w, h_w])
                        else:
                            w_val = cutlass.Float32(1.0)
                        if scale_in_w:
                            w_val = w_val * sm_scale
                    s_weights[w_base + wg_tidx] = w_val

                # Initialize per-query streaming state in SMEM (0 extra regs for large q_per_wg!).
                neg_inf = cutlass.Float32(_NEG_INF)
                sent_id = cutlass.Int32(_SENTINEL_ID)
                q_state_base = math_wg * cutlass.Int32(self.q_per_wg)
                if wg_tidx < cutlass.Int32(self.q_per_wg):
                    cpos = causal_cta_start + q_wg_offset + wg_tidx
                    vb = (cpos + cutlass.Int32(1)) // block_size
                    if vb > k_seq_len:
                        vb = k_seq_len
                    s_q_valid[q_state_base + wg_tidx] = vb
                    s_q_tau[q_state_base + wg_tidx] = neg_inf
                    s_q_tau_id[q_state_base + wg_tidx] = sent_id
                    s_q_flushed[q_state_base + wg_tidx] = cutlass.Int32(0)

                # Initialize Top-K buffers in SMEM to (-inf, SENTINEL_ID).
                wg_topk_base = math_wg * cutlass.Int32(self.q_per_wg * self.k_pad)
                wg_cand_base = math_wg * cutlass.Int32(self.q_per_wg * self.cand_cap)
                elems_per_thr = (self.k_pad + THREADS_PER_WARP_GROUP - 1) // THREADS_PER_WARP_GROUP
                for ql in cutlass.range_constexpr(self.q_per_wg):
                    q_off = wg_topk_base + cutlass.Int32(ql * self.k_pad)
                    for step in cutlass.range_constexpr(elems_per_thr):
                        idx = cutlass.Int32(step * THREADS_PER_WARP_GROUP) + wg_tidx
                        if cutlass.const_expr(self.k_pad < THREADS_PER_WARP_GROUP):
                            if idx < cutlass.Int32(self.k_pad):
                                s_top_sc[q_off + idx] = neg_inf
                                s_top_id[q_off + idx] = sent_id
                        else:
                            s_top_sc[q_off + idx] = neg_inf
                            s_top_id[q_off + idx] = sent_id

                cute.arch.fence_view_async_shared()
                wg_bar.sync()

                # Cache per-thread WGMMA column weights in registers: col = 8*no + 2*tid_in_grp + ni.
                num_no = self.bn_q // 8
                w_regs = cute.make_rmem_tensor(cute.make_layout((2 * num_no,)), cutlass.Float32)
                for no in cutlass.range_constexpr(num_no):
                    for ni in cutlass.range_constexpr(2):
                        col = cutlass.Int32(no * 8 + ni) + tid_in_grp * cutlass.Int32(2)
                        w_regs[no * 2 + ni] = s_weights[w_base + col]

                # Partition WGMMA fragments once: A = K[64, D], B = Q[BN_Q, D], C = [64 blocks, BN_Q].
                mma_thr = kq_mma.get_slice(wg_tidx)
                k_frag_staged = mma_thr.make_fragment_A(mma_thr.partition_A(s_k))
                q_frag = mma_thr.make_fragment_B(mma_thr.partition_B(s_q_wg))
                acc0 = mma_thr.make_fragment_C(mma_thr.partition_shape_C((self.bm_k, self.bn_q)))

                # Each thread holds 2 blocks along M: b0 = 16*warp + group_id, b1 = b0 + 8.
                b0_loc = wg_warp * cutlass.Int32(16) + group_id
                b1_loc = b0_loc + cutlass.Int32(8)
                # Active 64-thread ownership mapping: tid_in_grp in {0, 1} (or {2, 3} for odd H_PAD==4).
                b_loc_01 = b0_loc if tid_in_grp == cutlass.Int32(0) else b1_loc
                b_loc_23 = b0_loc if tid_in_grp == cutlass.Int32(2) else b1_loc

                cand_cnts = cute.make_rmem_tensor(cute.make_layout((self.q_per_wg,)), cutlass.Int32)
                for ql in cutlass.range_constexpr(self.q_per_wg):
                    cand_cnts[ql] = cutlass.Int32(0)
                q_scores = cute.make_rmem_tensor(cute.make_layout((self.q_per_wg,)), cutlass.Float32)
                q_loffs = cute.make_rmem_tensor(cute.make_layout((self.q_per_wg,)), cutlass.Int32)

                # 2. Main K-block streaming loop: 0-spill single-acc WGMMA(K@Q^T) -> Register Head Reduce -> 1-Barrier Top-K!
                # Two Math WGs naturally interleave WGMMA and epilogue/Top-K on the same SM without register spilling.
                for kt in cutlass.range(num_k_tiles, unroll=1):
                    k_handle = k_consumer.wait_and_advance()
                    k_frag_s = k_frag_staged[(None, None, None, k_handle.index)]
                    warpgroup.fence()
                    for k_blk in cutlass.range_constexpr(cute.size(q_frag, mode=[2])):
                        kq_mma.set(warpgroup.Field.ACCUMULATE, k_blk != 0)
                        cute.gemm(kq_mma, acc0, k_frag_s[None, None, k_blk], q_frag[None, None, k_blk], acc0)
                    warpgroup.commit_group()
                    warpgroup.wait_group(0)
                    k_handle.release()
                    self._consume_tile_acc(
                        acc0,
                        kt,
                        math_wg,
                        wg_tidx,
                        wg_warp,
                        lane,
                        group_id,
                        tid_in_grp,
                        b_loc_01,
                        b_loc_23,
                        q_wg_count,
                        wg_topk_base,
                        wg_cand_base,
                        q_state_base,
                        top_k,
                        sm_scale,
                        scale_in_w,
                        wg_bar,
                        w_regs,
                        cand_cnts,
                        q_scores,
                        q_loffs,
                        s_warp_cnt,
                        s_q_valid,
                        s_q_tau,
                        s_q_tau_id,
                        s_q_flushed,
                        s_top_sc,
                        s_top_id,
                        s_cand_sc,
                        s_cand_id,
                    )

                # 3. Final flush and store Top-K outputs to global memory.
                for ql in cutlass.range_constexpr(self.q_per_wg):
                    if cutlass.Int32(ql) < q_wg_count:
                        qs_slot = q_state_base + cutlass.Int32(ql)
                        top_off = wg_topk_base + cutlass.Int32(ql * self.k_pad)
                        cand_off = wg_cand_base + cutlass.Int32(ql * self.cand_cap)
                        cur_cand = cand_cnts[ql]
                        if cur_cand > cutlass.Int32(0):
                            first_fl = s_q_flushed[qs_slot] == cutlass.Int32(0)
                            self._flush_topk_wg(
                                wg_tidx,
                                wg_warp,
                                lane,
                                wg_bar,
                                s_top_sc,
                                s_top_id,
                                s_cand_sc,
                                s_cand_id,
                                top_off,
                                cand_off,
                                cur_cand,
                                first_fl,
                            )
                        q_glob = q_wg_start + cutlass.Int32(ql)
                        for step in cutlass.range_constexpr(elems_per_thr):
                            idx = cutlass.Int32(step * THREADS_PER_WARP_GROUP) + wg_tidx
                            if idx < top_k:
                                raw_id = s_top_id[top_off + idx]
                                raw_sc = s_top_sc[top_off + idx]
                                if raw_id == sent_id:
                                    out_ids[q_glob, idx] = cutlass.Int32(-1)
                                    out_scores[q_glob, idx] = neg_inf
                                else:
                                    out_ids[q_glob, idx] = raw_id
                                    out_scores[q_glob, idx] = raw_sc


def _fake_dynamic_2d(dtype, dim1: int, align: int = 16):
    return make_fake_compact_tensor(
        dtype,
        (cute.sym_int(), dim1),
        stride_order=(1, 0),
        assumed_align=align,
    )


def _fake_dynamic_3d(dtype, dim1: int, dim2: int, align: int = 16):
    return make_fake_compact_tensor(
        dtype,
        (cute.sym_int(), dim1, dim2),
        stride_order=(2, 1, 0),
        assumed_align=align,
    )


def _get_compiled_indexer(
    *,
    num_heads: int,
    head_dim: int,
    top_k: int,
    mode: int,
    has_weights: bool,
    weights_is_bf16: bool,
):
    h_pad, k_pad, cand_cap, bn_q, q_per_wg, num_math_wgs, k_stages = _select_schedule_config(num_heads, head_dim, top_k)
    key = (num_heads, head_dim, h_pad, k_pad, cand_cap, bn_q, q_per_wg, num_math_wgs, k_stages, mode, has_weights, weights_is_bf16)
    compiled = _compiled_indexer_cache.get(key)
    if compiled is not None:
        return compiled, q_per_wg * num_math_wgs

    kernel = Sm90BlockIndexerKernel(
        num_heads=num_heads,
        head_dim=head_dim,
        h_pad=h_pad,
        k_pad=k_pad,
        cand_cap=cand_cap,
        bn_q=bn_q,
        q_per_wg=q_per_wg,
        num_math_wgs=num_math_wgs,
        k_stages=k_stages,
        mode=mode,
        has_weights=has_weights,
        weights_is_bf16=weights_is_bf16,
    )
    q_fake = _fake_dynamic_3d(cutlass.BFloat16, num_heads, head_dim, align=16)
    k_fake = _fake_dynamic_2d(cutlass.BFloat16, head_dim, align=16)
    w_dtype = cutlass.BFloat16 if weights_is_bf16 else cutlass.Float32
    w_fake = _fake_dynamic_2d(w_dtype, num_heads, align=4)
    tile_fake = _fake_dynamic_2d(cutlass.Int32, 5, align=4)
    out_ids_fake = make_fake_compact_tensor(
        cutlass.Int32,
        (cute.sym_int(), cute.sym_int()),
        stride_order=(1, 0),
        assumed_align=4,
    )
    out_scores_fake = make_fake_compact_tensor(
        cutlass.Float32,
        (cute.sym_int(), cute.sym_int()),
        stride_order=(1, 0),
        assumed_align=4,
    )
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile[(cute.GPUArch(TARGET_ARCH), cute.EnableTVMFFI(True))](
        kernel,
        q_fake,
        k_fake,
        w_fake,
        tile_fake,
        out_ids_fake,
        out_scores_fake,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(4),
        cutlass.Int32(top_k),
        cutlass.Float32(1.0),
        stream_fake,
    )
    _compiled_indexer_cache[key] = compiled
    return compiled, q_per_wg * num_math_wgs


@torch.no_grad()
def sm90_block_indexer(
    qi: torch.Tensor,
    kbar: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    plan: BlockIndexerPlan | DsaSelectionPlan,
    workspace: BlockIndexerWorkspace | None = None,
    sm_scale: float = 1.0,
    mode: str = "dsa",
    index_cache: BlockSparseIndexCache | None = None,
    cache_key: Hashable | None = None,
    cached_result: BlockIndexerResult | None = None,
) -> BlockIndexerResult:
    """Fused SM90 online block-sparse Top-K indexer with zero HBM logit scratch."""

    if isinstance(plan, DsaSelectionPlan):
        plan = BlockIndexerPlan.from_dsa_plan(plan)
    if not isinstance(plan, BlockIndexerPlan):
        raise TypeError("plan must be a BlockIndexerPlan or DsaSelectionPlan")
    mode_norm = mode.lower()
    if mode_norm not in _MODE_MAP:
        raise ValueError(f"mode must be one of {tuple(_MODE_MAP)}, got {mode!r}")
    mode_id = _MODE_MAP[mode_norm]

    if cached_result is not None:
        if not isinstance(cached_result, BlockIndexerResult):
            raise TypeError("cached_result must be a BlockIndexerResult")
        if cached_result.plan != plan:
            raise ValueError("cached_result plan does not match the active plan")
        return BlockIndexerResult(
            block_ids=cached_result.block_ids,
            scores=cached_result.scores,
            plan=plan,
            mode=mode_norm,
            reused_from=cached_result.reused_from or "explicit_cached_result",
        )
    if index_cache is not None and cache_key is not None:
        hit = index_cache.get(cache_key)
        if hit is not None:
            if hit.plan != plan:
                raise ValueError("index_cache entry plan does not match the active plan")
            return BlockIndexerResult(
                block_ids=hit.block_ids,
                scores=hit.scores,
                plan=plan,
                mode=mode_norm,
                reused_from=cache_key,
            )

    if isinstance(sm_scale, bool) or not isinstance(sm_scale, (int, float)) or not math.isfinite(sm_scale):
        raise ValueError("sm_scale must be a finite scalar")
    if qi.ndim != 3 or qi.shape[0] != plan.total_queries:
        raise ValueError(f"qi must have shape [{plan.total_queries}, H, D], got {tuple(qi.shape)}")
    H, D = int(qi.shape[1]), int(qi.shape[2])
    if not 1 <= H <= 64:
        raise ValueError(f"SM90 block indexer supports 1 <= H <= 64, got H={H}")
    if D not in (64, 128):
        raise ValueError(f"SM90 block indexer supports D in (64, 128), got D={D}")
    if kbar.ndim == 3:
        if kbar.shape != (plan.total_blocks, 1, D):
            raise ValueError(f"kbar must have shape [{plan.total_blocks}, 1, {D}], got {tuple(kbar.shape)}")
        k_2d = kbar.view(plan.total_blocks, D)
    elif kbar.ndim == 2:
        if kbar.shape != (plan.total_blocks, D):
            raise ValueError(f"kbar must have shape [{plan.total_blocks}, {D}], got {tuple(kbar.shape)}")
        k_2d = kbar
    else:
        raise ValueError(f"kbar must be 2D or 3D, got {kbar.ndim}D")

    if qi.device.type != "cuda" or kbar.device != qi.device:
        raise ValueError("qi and kbar must be CUDA tensors on the same device")
    if qi.dtype != torch.bfloat16 or kbar.dtype != torch.bfloat16:
        raise TypeError("qi and kbar must be torch.bfloat16")
    if not qi.is_contiguous() or not kbar.is_contiguous():
        raise ValueError("qi and kbar must be contiguous")

    has_weights = weights is not None
    if not has_weights:
        if mode_id == MODE_DSA:
            raise ValueError("weights is required for DSA/CSA/QSA scoring mode")
        weights_is_bf16 = False
        dev_idx = qi.device.index if qi.device.index is not None else torch.cuda.current_device()
        w_key = (dev_idx, H)
        w_arg = _dummy_weights_cache.get(w_key)
        if w_arg is None:
            w_arg = torch.empty((1, H), dtype=torch.float32, device=qi.device)
            _dummy_weights_cache[w_key] = w_arg
    else:
        if weights.device != qi.device or not weights.is_contiguous():
            raise ValueError("weights must be contiguous on the same CUDA device as qi")
        if weights.shape != (plan.total_queries, H):
            raise ValueError(f"weights must have shape [{plan.total_queries}, {H}], got {tuple(weights.shape)}")
        if weights.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("weights must be bfloat16 or float32")
        weights_is_bf16 = weights.dtype == torch.bfloat16
        w_arg = weights

    _require_sm90_environment(qi.device)

    compiled, q_per_cta = _get_compiled_indexer(
        num_heads=H,
        head_dim=D,
        top_k=plan.top_k,
        mode=mode_id,
        has_weights=has_weights,
        weights_is_bf16=weights_is_bf16,
    )

    if workspace is None:
        workspace = BlockIndexerWorkspace.from_plan(plan, qi.device)
    else:
        if workspace.plan != plan:
            raise ValueError("workspace plan does not match the supplied plan")
        if workspace.device != qi.device:
            raise ValueError("workspace device does not match qi device")

    tile_table = workspace.prepare_tile_table(q_per_cta)
    num_tiles = int(tile_table.shape[0])

    compiled(
        qi,
        k_2d,
        w_arg,
        tile_table,
        workspace.block_ids,
        workspace.scores,
        cutlass.Int32(num_tiles),
        cutlass.Int32(plan.total_blocks),
        cutlass.Int32(plan.block_size),
        cutlass.Int32(plan.top_k),
        cutlass.Float32(float(sm_scale)),
    )

    result = BlockIndexerResult(
        block_ids=workspace.block_ids,
        scores=workspace.scores,
        plan=plan,
        mode=mode_norm,
        reused_from=None,
    )
    if index_cache is not None and cache_key is not None:
        index_cache.put(cache_key, result)
    return result


@torch.no_grad()
def sm90_dsa_select(
    qi: torch.Tensor,
    kbar: torch.Tensor,
    weights: torch.Tensor,
    *,
    plan: DsaSelectionPlan | BlockIndexerPlan,
    workspace: BlockIndexerWorkspace | None = None,
    sm_scale: float = 1.0,
    index_cache: BlockSparseIndexCache | None = None,
    cache_key: Hashable | None = None,
    cached_result: BlockIndexerResult | None = None,
) -> BlockIndexerResult:
    """Drop-in zero-scratch SM90 DSA/CSA/QSA block selector compatible with ``DsaSelectionPlan``."""

    return sm90_block_indexer(
        qi,
        kbar,
        weights,
        plan=plan,
        workspace=workspace,
        sm_scale=sm_scale,
        mode="dsa",
        index_cache=index_cache,
        cache_key=cache_key,
        cached_result=cached_result,
    )


@torch.no_grad()
def sm90_msa_select(
    qi: torch.Tensor,
    kbar: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    plan: BlockIndexerPlan | DsaSelectionPlan,
    workspace: BlockIndexerWorkspace | None = None,
    sm_scale: float = 1.0,
    index_cache: BlockSparseIndexCache | None = None,
    cache_key: Hashable | None = None,
    cached_result: BlockIndexerResult | None = None,
) -> BlockIndexerResult:
    """SM90 exp-free linear block router (MiniMax M3.1 MSA contract)."""

    return sm90_block_indexer(
        qi,
        kbar,
        weights,
        plan=plan,
        workspace=workspace,
        sm_scale=sm_scale,
        mode="msa",
        index_cache=index_cache,
        cache_key=cache_key,
        cached_result=cached_result,
    )


@torch.no_grad()
def reference_block_indexer(
    qi: torch.Tensor,
    kbar: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    plan: BlockIndexerPlan | DsaSelectionPlan,
    sm_scale: float = 1.0,
    mode: str = "dsa",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 PyTorch reference with deterministic tie-breaking (smaller block_id wins)."""

    if isinstance(plan, DsaSelectionPlan):
        plan = BlockIndexerPlan.from_dsa_plan(plan)
    mode_id = _MODE_MAP[mode.lower()]
    device = qi.device
    T_q, H, D = qi.shape
    k_2d = kbar.view(plan.total_blocks, D).float()
    q_f = qi.float()
    w_f = torch.ones((T_q, H), dtype=torch.float32, device=device) if weights is None else weights.float()

    out_ids = torch.full((T_q, plan.top_k), -1, dtype=torch.int32, device=device)
    out_scores = torch.full((T_q, plan.top_k), _NEG_INF, dtype=torch.float32, device=device)

    for seq in range(plan.num_sequences):
        qs, qe = plan.cu_seqlens_q[seq], plan.cu_seqlens_q[seq + 1]
        ks, ke = plan.cu_seqlens_k[seq], plan.cu_seqlens_k[seq + 1]
        off = plan.q_causal_offsets[seq]
        k_len = ke - ks
        dots = torch.einsum("qhd,kd->qhk", q_f[qs:qe], k_2d[ks:ke]) * float(sm_scale)
        if mode_id == MODE_DSA:
            dots = torch.relu(dots)
        scores = torch.einsum("qhk,qh->qk", dots, w_f[qs:qe])
        for r in range(qe - qs):
            valid = min(k_len, (off + r + 1) // plan.block_size)
            if valid == 0:
                continue
            row = scores[r, :valid]
            sorted_vals, sorted_idx = torch.sort(row, descending=True, stable=True)
            take = min(valid, plan.top_k)
            out_ids[qs + r, :take] = sorted_idx[:take].to(torch.int32)
            out_scores[qs + r, :take] = sorted_vals[:take]

    return out_ids, out_scores


__all__ = [
    "SUPPORTED_CUTLASS_DSL_SPECIFIER",
    "BlockIndexerPlan",
    "BlockIndexerResult",
    "BlockIndexerWorkspace",
    "BlockSparseIndexCache",
    "Sm90BlockIndexerKernel",
    "reference_block_indexer",
    "sm90_block_indexer",
    "sm90_dsa_select",
    "sm90_msa_select",
]
