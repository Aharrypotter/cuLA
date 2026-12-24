# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 pure-Python CuTeDSL KV-Outer two-phase atomic-free block-sparse attention (Stage B).

Consumes Stage A's per-query Top-K block indices (``block_ids: [T_q, top_k]``) and
computes exact block-sparse attention using the Hopper KV-Outer paradigm (MiniMax M3.1 /
Qwen4 QSA / Ling-3.2 CSA):

1. **Inverted KV-Outer schedule (``build_kv_outer_schedule``)**:
   Groups selected blocks into 64-token KV tiles, builds a CSR inverted index from each
   active KV tile to the hitting 64-token Q tiles with compact per-query sub-block bitmasks
   (supporting exact per-query selection for ``block_size`` in ``{4, 8, 16, 32, 64}``), and
   partitions active KV tiles into ``num_splits`` disjoint load-balanced KV shards.
2. **Phase 1 (``Sm90KvOuterPhase1Kernel`` — TMA + WGMMA KV-Outer, atomic-free)**:
   Each CTA owns one ``(kv_shard, kv_head, gqa_group)``. Outer loop loads ``K[64, D]`` and
   ``V[64, D]`` ONCE into SMEM via Hopper TMA; inner loop iterates over all hitting Q tiles
   and GQA query heads, running ``S = Q @ K^T`` (SS WGMMA), exact sub-block + causal masking,
   in-register ``P = exp2(S - m)`` conversion, ``O = P @ V`` (RS WGMMA), and atomic-free
   online-softmax accumulation into private ``partial_O[shard]`` / ``partial_LSE[shard]``.
3. **Phase 2 (``Sm90KvOuterPhase2MergeKernel`` — atomic-free LSE merge)**:
   Pure CuTeDSL SM90 parallel reduction across ``num_splits`` shards with zero atomics and
   zero NaNs on empty-causal rows.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.warpgroup as warpgroup
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
import torch
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T as _T
from packaging.specifiers import SpecifierSet

from cula._metadata import as_boundaries
from cula.ops._mlir_compat import llvm as _llvm
from cula.ops.hybrid.sm90.block_indexer import (
    SUPPORTED_CUTLASS_DSL_SPECIFIER,
    BlockIndexerResult,
    _as_nonnegative,
)

TARGET_ARCH = "sm_90a"
SM90_OPTIN_SMEM_LIMIT_BYTES = 227328
SMEM_ALIGNMENT_BYTES = 1024
THREADS_PER_WARP_GROUP = 128

_BM_Q = 64
_BN_KV = 64
_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
_NEG_INF = float("-inf")

_supported_cutlass_dsl_versions = SpecifierSet(SUPPORTED_CUTLASS_DSL_SPECIFIER)
_compiled_phase1_cache: dict[tuple[int, int, int, bool], object] = {}
_compiled_phase2_cache: dict[tuple[int, bool], object] = {}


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


@cutlass.dsl_user_op
def _exp2_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = _llvm.inline_asm(
        _T.f32(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@cutlass.dsl_user_op
def _log2_f32(a: cutlass.Float32, *, loc=None, ip=None) -> cutlass.Float32:
    res = _llvm.inline_asm(
        _T.f32(),
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        "lg2.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=_llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(res)


@functools.cache
def _require_sm90_environment(device: torch.device) -> None:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("SM90 KV-Outer sparse attention requires CUDA tensors")
    installed_version = version("nvidia-cutlass-dsl")
    if installed_version not in _supported_cutlass_dsl_versions:
        raise RuntimeError(
            f"SM90 KV-Outer sparse attention requires nvidia-cutlass-dsl{SUPPORTED_CUTLASS_DSL_SPECIFIER}, "
            f"found {installed_version}"
        )
    capability = torch.cuda.get_device_capability(device)
    if capability != (9, 0):
        raise RuntimeError(f"SM90 KV-Outer sparse attention requires Hopper SM90, found {capability}")


@dataclass(frozen=True, slots=True)
class KvOuterSchedule:
    """Device-resident inverted KV-tile -> Q-tile schedule for atomic-free KV-Outer execution."""

    block_size: int
    num_splits: int
    total_queries: int
    total_keys: int
    num_active_kv_tiles: int
    num_edges: int
    # [num_splits + 1] int32: active KV tile range owned exclusively by shard s
    shard_kv_offsets: torch.Tensor
    # [num_active_kv_tiles, 5] int32: (k_tok_start, k_tok_len, k_local_tok_start, edge_start, edge_end)
    kv_tile_meta: torch.Tensor
    # [num_q_tiles, 3] int32: (q_tok_start, q_tok_len, q_causal_start)
    q_tile_meta: torch.Tensor
    # [num_edges] int32: hitting q_tile index
    edge_q_tile: torch.Tensor
    # [num_edges, 64] int32: per-query sub-block bitmask (bit j = sub-block j selected)
    edge_masks: torch.Tensor


@torch.no_grad()
def build_kv_outer_schedule(
    block_ids: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | Sequence[int],
    cu_seqlens_k: torch.Tensor | Sequence[int],
    block_size: int,
    q_causal_offsets: torch.Tensor | Sequence[int] | None = None,
    num_splits: int = 4,
) -> KvOuterSchedule:
    """Build the GPU-resident inverted KV-tile -> Q-tile schedule from Stage A ``block_ids``.

    Parameters
    ----------
    block_ids:
        ``[T_q, top_k]`` int32 CUDA tensor of sequence-local block IDs (``-1`` for invalid).
    cu_seqlens_q:
        Host sequence token boundaries for queries (length ``B + 1``).
    cu_seqlens_k:
        Host sequence **token** boundaries for K/V (length ``B + 1``).
    block_size:
        Stage A block size in tokens (must divide ``64``: ``4, 8, 16, 32, 64``).
    q_causal_offsets:
        Optional host causal starting token positions per sequence (length ``B``).
    num_splits:
        Number of disjoint KV shards for atomic-free parallelism across SMs.
    """

    if block_size not in (4, 8, 16, 32, 64):
        raise ValueError(f"KV-Outer schedule supports block_size in (4, 8, 16, 32, 64), got {block_size}")
    if isinstance(num_splits, bool) or not isinstance(num_splits, int) or num_splits < 1:
        raise ValueError("num_splits must be a positive integer")
    if block_ids.ndim != 2 or block_ids.dtype != torch.int32 or not block_ids.is_cuda:
        raise ValueError("block_ids must be a 2D int32 CUDA tensor [T_q, top_k]")

    cu_q = as_boundaries(cu_seqlens_q, name="cu_seqlens_q")
    cu_k = as_boundaries(cu_seqlens_k, name="cu_seqlens_k")
    if len(cu_q) != len(cu_k):
        raise ValueError("cu_seqlens_q and cu_seqlens_k must have identical length")
    batch = len(cu_q) - 1
    total_q = cu_q[-1]
    total_k = cu_k[-1]
    if block_ids.shape[0] != total_q:
        raise ValueError(f"block_ids rows {block_ids.shape[0]} != total_queries {total_q}")
    offsets = (
        (0,) * batch
        if q_causal_offsets is None
        else _as_nonnegative(q_causal_offsets, entries=batch, name="q_causal_offsets")
    )

    device = block_ids.device
    subs_per_tile = _BN_KV // block_size

    # Build compact per-sequence metadata on GPU (O(batch), zero Python loop over KV tiles!).
    q_tile_rows: list[tuple[int, int, int]] = []
    q_row_to_tile = torch.empty(total_q, dtype=torch.int64, device=device)
    q_row_in_tile = torch.empty(total_q, dtype=torch.int64, device=device)
    q_row_seq = torch.empty(total_q, dtype=torch.int64, device=device)

    seq_k_starts: list[int] = []
    seq_k_lens: list[int] = []
    seq_kv_bases: list[int] = []
    seq_max_kvts: list[int] = []
    kv_base_acc = 0
    for seq in range(batch):
        qs, qe = cu_q[seq], cu_q[seq + 1]
        ks, ke = cu_k[seq], cu_k[seq + 1]
        q_len = qe - qs
        k_len = ke - ks
        off = offsets[seq]
        n_kv_tiles = (k_len + _BN_KV - 1) // _BN_KV
        seq_k_starts.append(ks)
        seq_k_lens.append(k_len)
        seq_kv_bases.append(kv_base_acc)
        seq_max_kvts.append(n_kv_tiles)
        kv_base_acc += n_kv_tiles

        seq_q_tile_base = len(q_tile_rows)
        n_q_tiles = (q_len + _BM_Q - 1) // _BM_Q
        for qt_loc in range(n_q_tiles):
            loc_q = qt_loc * _BM_Q
            q_tile_rows.append((qs + loc_q, min(_BM_Q, q_len - loc_q), off + loc_q))

        idx_seq = torch.arange(q_len, dtype=torch.int64, device=device)
        q_row_to_tile[qs:qe] = seq_q_tile_base + (idx_seq // _BM_Q)
        q_row_in_tile[qs:qe] = idx_seq % _BM_Q
        q_row_seq[qs:qe] = seq

    q_tile_meta = torch.tensor(q_tile_rows, dtype=torch.int32, device=device).contiguous()
    seq_k_start_t = torch.tensor(seq_k_starts, dtype=torch.int64, device=device)
    seq_k_len_t = torch.tensor(seq_k_lens, dtype=torch.int64, device=device)
    seq_kv_base_t = torch.tensor(seq_kv_bases, dtype=torch.int64, device=device)
    seq_max_kvt_t = torch.tensor(seq_max_kvts, dtype=torch.int64, device=device)
    total_q_tiles = len(q_tile_rows)

    # Vectorized GPU inversion: (q_row, block_id) -> unique (kv_tile, q_tile) edges + 64-row bitmasks.
    valid_mask = block_ids >= 0
    if not bool(valid_mask.any()):
        return KvOuterSchedule(
            block_size=block_size,
            num_splits=num_splits,
            total_queries=total_q,
            total_keys=total_k,
            num_active_kv_tiles=0,
            num_edges=0,
            shard_kv_offsets=torch.zeros(num_splits + 1, dtype=torch.int32, device=device),
            kv_tile_meta=torch.empty((0, 5), dtype=torch.int32, device=device),
            q_tile_meta=q_tile_meta,
            edge_q_tile=torch.empty((0,), dtype=torch.int32, device=device),
            edge_masks=torch.empty((0, _BM_Q), dtype=torch.int32, device=device),
        )

    nz_q, nz_k = valid_mask.nonzero(as_tuple=True)
    bids = block_ids[nz_q, nz_k].to(torch.int64)
    loc_kvt = bids // subs_per_tile
    sub_bit = bids % subs_per_tile
    nz_seq = q_row_seq[nz_q]

    in_bounds = loc_kvt < seq_max_kvt_t[nz_seq]
    nz_q = nz_q[in_bounds]
    nz_seq = nz_seq[in_bounds]
    loc_kvt = loc_kvt[in_bounds]
    sub_bit = sub_bit[in_bounds]

    glob_kvt = seq_kv_base_t[nz_seq] + loc_kvt
    glob_qt = q_row_to_tile[nz_q]
    q_in_t = q_row_in_tile[nz_q]

    edge_keys = glob_kvt * (total_q_tiles + 1) + glob_qt
    uniq_edge_keys, inv_edge = torch.unique(edge_keys, sorted=True, return_inverse=True)
    num_edges = int(uniq_edge_keys.numel())
    edge_kvt = uniq_edge_keys // (total_q_tiles + 1)
    edge_qt = (uniq_edge_keys % (total_q_tiles + 1)).to(torch.int32).contiguous()

    bit_key = (inv_edge * _BM_Q + q_in_t) * subs_per_tile + sub_bit
    uniq_bit_key = torch.unique(bit_key, sorted=False)
    u_sub = uniq_bit_key % subs_per_tile
    u_slot = uniq_bit_key // subs_per_tile
    edge_masks_flat = torch.zeros(num_edges * _BM_Q, dtype=torch.int32, device=device)
    edge_masks_flat.scatter_add_(0, u_slot, (torch.ones_like(u_sub, dtype=torch.int32) << u_sub.to(torch.int32)))
    edge_masks = edge_masks_flat.view(num_edges, _BM_Q).contiguous()

    # Build CSR offsets and compute active KV tile metadata directly on GPU (O(num_active_kv)).
    uniq_kvt, kvt_counts = torch.unique_consecutive(edge_kvt, return_counts=True)
    num_active_kv = int(uniq_kvt.numel())
    edge_ends = torch.cumsum(kvt_counts, dim=0, dtype=torch.int32)
    edge_starts = edge_ends - kvt_counts.to(torch.int32)

    active_seq = torch.searchsorted(seq_kv_base_t, uniq_kvt, right=True) - 1
    active_loc_kvt = uniq_kvt - seq_kv_base_t[active_seq]
    active_loc_tok = active_loc_kvt * _BN_KV
    active_tok_start = (seq_k_start_t[active_seq] + active_loc_tok).to(torch.int32)
    active_tok_len = (seq_k_len_t[active_seq] - active_loc_tok).clamp(max=_BN_KV).to(torch.int32)
    active_loc_tok_i32 = active_loc_tok.to(torch.int32)

    kv_tile_meta = torch.stack(
        [active_tok_start, active_tok_len, active_loc_tok_i32, edge_starts, edge_ends],
        dim=1,
    ).contiguous()

    # Partition active KV tiles into `num_splits` disjoint shards balanced by edge count.
    if num_splits == 1 or num_active_kv == 0:
        shard_offsets = torch.tensor([0, num_active_kv], dtype=torch.int32, device=device)
        eff_splits = 1
    else:
        eff_splits = min(num_splits, num_active_kv)
        targets = torch.linspace(0, num_edges, eff_splits + 1, device=device)[1:-1]
        split_pts = torch.searchsorted(edge_ends.to(torch.float32), targets, right=False).to(torch.int32)
        # Ensure strictly non-decreasing bounds clamped to [0, num_active_kv].
        shard_offsets = torch.empty(eff_splits + 1, dtype=torch.int32, device=device)
        shard_offsets[0] = 0
        shard_offsets[1:-1] = split_pts.clamp(0, num_active_kv)
        shard_offsets[-1] = num_active_kv

    return KvOuterSchedule(
        block_size=block_size,
        num_splits=eff_splits,
        total_queries=total_q,
        total_keys=total_k,
        num_active_kv_tiles=num_active_kv,
        num_edges=num_edges,
        shard_kv_offsets=shard_offsets.contiguous(),
        kv_tile_meta=kv_tile_meta,
        q_tile_meta=q_tile_meta,
        edge_q_tile=edge_qt,
        edge_masks=edge_masks,
    )


@dataclass
class KvOuterWorkspace:
    """Reusable caller-owned partial buffers for zero-allocation / CUDA Graph execution."""

    max_splits: int
    total_queries: int
    num_q_heads: int
    head_dim: int
    device: torch.device
    partial_o: torch.Tensor  # [max_splits, H_q, T_q, D] fp32 (L2-contiguous per head!)
    partial_lse: torch.Tensor  # [max_splits, H_q, T_q] fp32
    out: torch.Tensor  # [T_q, H_q, D] bf16
    lse: torch.Tensor  # [T_q, H_q] fp32

    @classmethod
    def allocate(
        cls,
        *,
        max_splits: int,
        total_queries: int,
        num_q_heads: int,
        head_dim: int,
        device: torch.device | str,
    ) -> KvOuterWorkspace:
        dev = torch.device(device)
        return cls(
            max_splits=max_splits,
            total_queries=total_queries,
            num_q_heads=num_q_heads,
            head_dim=head_dim,
            device=dev,
            partial_o=torch.empty((max_splits, num_q_heads, total_queries, head_dim), dtype=torch.float32, device=dev),
            partial_lse=torch.empty((max_splits, num_q_heads, total_queries), dtype=torch.float32, device=dev),
            out=torch.empty((total_queries, num_q_heads, head_dim), dtype=torch.bfloat16, device=dev),
            lse=torch.empty((total_queries, num_q_heads), dtype=torch.float32, device=dev),
        )


class Sm90KvOuterPhase1Kernel:
    """Hopper SM90a pure-Python CuTeDSL KV-Outer Phase 1 kernel (TMA + WGMMA, atomic-free).

    Outer loop iterates over KV tiles belonging exclusively to ``(shard_id, kv_head)``:
    loads ``K[64, D]`` and ``V[D, 64]`` ONCE via TMA into SMEM, then iterates over all
    hitting Q tiles and GQA query heads with WGMMA ``S = Q @ K^T`` + exact mask + in-reg
    ``P @ V`` + atomic-free online softmax merge into ``partial_O[shard_id]``.
    """

    def __init__(
        self,
        *,
        head_dim: int,
        block_size: int,
        gqa_group: int,
        causal: bool,
    ):
        self.head_dim = head_dim
        self.block_size = block_size
        self.block_shift = block_size.bit_length() - 1
        self.gqa_group = gqa_group
        self.causal = causal
        self.bm = _BM_Q
        self.bn = _BN_KV
        self.kv_stages = 2
        self.threads_per_cta = 2 * THREADS_PER_WARP_GROUP
        self.math_signaling_threads = 4
        self.shared_storage = None
        self.dynamic_smem_bytes = 0
        self.k_tma_bytes = 0
        self.v_tma_bytes = 0

    @staticmethod
    def _convert_c_layout_to_a_layout(c_layout, a_value_layout):
        return cute.make_layout(
            (
                a_value_layout,
                c_layout.shape[1],
                (
                    c_layout.shape[2],
                    cute.size(c_layout, mode=[0]) // cute.size(a_value_layout),
                ),
            ),
            stride=(
                c_layout.stride[0],
                c_layout.stride[1],
                (
                    c_layout.stride[2],
                    cute.size(a_value_layout, mode=[2]) * c_layout.stride[0][2],
                ),
            ),
        )

    @staticmethod
    @cute.jit
    def _make_p_operand(acc_s, operand_layout_tv):
        a_layout = Sm90KvOuterPhase1Kernel._convert_c_layout_to_a_layout(acc_s.layout, operand_layout_tv.shape[1])
        operand = cute.make_rmem_tensor_like(a_layout, cutlass.BFloat16)
        operand_as_acc = cute.make_tensor(operand.iterator, acc_s.layout)
        operand_as_acc.store(acc_s.load().to(cutlass.BFloat16))
        return operand

    @cute.jit
    def __call__(
        self,
        q_in: cute.Tensor,  # [T_q, H_q, D] bf16
        k_in: cute.Tensor,  # [T_k, H_kv, D] bf16
        v_in: cute.Tensor,  # [T_k, H_kv, D] bf16
        shard_kv_offsets: cute.Tensor,  # [S+1] i32
        kv_tile_meta: cute.Tensor,  # [M_kv, 5] i32
        q_tile_meta: cute.Tensor,  # [M_q, 3] i32
        edge_q_tile: cute.Tensor,  # [E] i32
        edge_masks: cute.Tensor,  # [E, 64] i32
        partial_o: cute.Tensor,  # [S, T_q, H_q, D] f32
        partial_lse: cute.Tensor,  # [S, T_q, H_q] f32
        num_splits: cutlass.Int32,
        num_kv_heads: cutlass.Int32,
        total_keys: cutlass.Int32,
        sm_scale_log2: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        bf16 = cutlass.BFloat16
        f32 = cutlass.Float32
        i32 = cutlass.Int32
        k_major = warpgroup.OperandMajorMode.K
        mn_major = warpgroup.OperandMajorMode.MN
        row_major = utils.LayoutEnum.ROW_MAJOR
        col_major = utils.LayoutEnum.COL_MAJOR

        # Global views for TMA K (T_k, D, H_kv) and TMA V (D, T_k, H_kv).
        k_gmem = cute.make_tensor(
            k_in.iterator,
            cute.make_layout((total_keys, self.head_dim, num_kv_heads), stride=(num_kv_heads * self.head_dim, 1, self.head_dim)),
        )
        v_gmem = cute.make_tensor(
            v_in.iterator,
            cute.make_layout((self.head_dim, total_keys, num_kv_heads), stride=(1, num_kv_heads * self.head_dim, self.head_dim)),
        )

        # WGMMA 1: S = Q @ K^T -> (64, 64) = (64, D) @ (64, D)^T (SS)
        qk_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_major, k_major, f32, (1, 1, 1), (self.bm, self.bn), warpgroup.OperandSource.SMEM
        )
        # WGMMA 2: O = P @ V -> (64, D) = (64, 64) @ (D, 64)^T (RS, V is MN-major (D, 64)!)
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_major, mn_major, f32, (1, 1, 1), (self.bm, self.head_dim), warpgroup.OperandSource.RMEM
        )

        q_smem_layout = sm90_utils.make_smem_layout_a(row_major, (self.bm, self.bn, self.head_dim), bf16, 1)
        k_smem_layout = sm90_utils.make_smem_layout_b(row_major, (self.bm, self.bn, self.head_dim), bf16, self.kv_stages)
        v_smem_layout = sm90_utils.make_smem_layout_b(col_major, (self.bm, self.head_dim, self.bn), bf16, self.kv_stages)

        k_stage_layout = cute.slice_(k_smem_layout, (None, None, 0))
        v_stage_layout = cute.slice_(v_smem_layout, (None, None, 0))

        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            k_gmem,
            k_stage_layout,
            (self.bn, self.head_dim),
        )
        v_tma_atom, v_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            v_gmem,
            v_stage_layout,
            (self.head_dim, self.bn),
        )
        self.k_tma_bytes = cute.size_in_bytes(bf16, k_stage_layout)
        self.v_tma_bytes = cute.size_in_bytes(bf16, v_stage_layout)

        @cute.struct
        class SharedStorage:
            k_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * self.kv_stages]
            v_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * self.kv_stages]
            s_mask: cute.struct.Align[cute.struct.MemRange[i32, self.bm], 16]
            q: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(q_smem_layout)], SMEM_ALIGNMENT_BYTES]
            k: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_smem_layout)], SMEM_ALIGNMENT_BYTES]
            v: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(v_smem_layout)], SMEM_ALIGNMENT_BYTES]

        self.shared_storage = SharedStorage
        self.dynamic_smem_bytes = SharedStorage.size_in_bytes()
        assert self.dynamic_smem_bytes <= SM90_OPTIN_SMEM_LIMIT_BYTES

        self.kernel(
            q_in,
            shard_kv_offsets,
            kv_tile_meta,
            q_tile_meta,
            edge_q_tile,
            edge_masks,
            partial_o,
            partial_lse,
            sm_scale_log2,
            qk_mma,
            pv_mma,
            k_tma_atom,
            k_tma_tensor,
            v_tma_atom,
            v_tma_tensor,
            q_smem_layout,
            k_smem_layout,
            v_smem_layout,
        ).launch(
            grid=(num_splits, num_kv_heads, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=self.dynamic_smem_bytes,
            stream=stream,
            min_blocks_per_mp=2,
        )

    @cute.kernel
    def kernel(
        self,
        q_in: cute.Tensor,
        shard_kv_offsets: cute.Tensor,
        kv_tile_meta: cute.Tensor,
        q_tile_meta: cute.Tensor,
        edge_q_tile: cute.Tensor,
        edge_masks: cute.Tensor,
        partial_o: cute.Tensor,
        partial_lse: cute.Tensor,
        sm_scale_log2: cutlass.Float32,
        qk_mma: cute.TiledMma,
        pv_mma: cute.TiledMma,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        v_tma_atom: cute.CopyAtom,
        v_tma_tensor: cute.Tensor,
        q_smem_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
        v_smem_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        shard_id, h_kv, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = cute.arch.make_warp_uniform(tidx // cutlass.Int32(THREADS_PER_WARP_GROUP))

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_mask = storage.s_mask.get_tensor(cute.make_layout((self.bm,)))
        s_q = storage.q.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
        s_k = storage.k.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        s_v = storage.v.get_tensor(v_smem_layout.outer, swizzle=v_smem_layout.inner)
        s_q_2d = s_q[(None, None, 0)]

        kv_start = shard_kv_offsets[shard_id]
        kv_end = shard_kv_offsets[shard_id + cutlass.Int32(1)]

        prod_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.math_signaling_threads)
        k_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.k_mbarriers.data_ptr(),
            num_stages=self.kv_stages,
            producer_group=prod_group,
            consumer_group=cons_group,
            tx_count=self.k_tma_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            tidx=tidx,
            defer_sync=True,
        )
        v_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.v_mbarriers.data_ptr(),
            num_stages=self.kv_stages,
            producer_group=prod_group,
            consumer_group=cons_group,
            tx_count=self.v_tma_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            tidx=tidx,
            defer_sync=False,
        )
        k_producer, k_consumer = k_pipeline.make_participants()
        v_producer, v_consumer = v_pipeline.make_participants()

        k_head_tma = k_tma_tensor[(None, None, h_kv)]
        v_head_tma = v_tma_tensor[(None, None, h_kv)]

        if wg_idx == cutlass.Int32(0):
            # Producer Warpgroup: warp 0 streams K tiles, warp 1 streams V tiles in parallel.
            if warp_idx == cutlass.Int32(0):
                kvt_k = kv_start
                while kvt_k < kv_end:
                    k_tok_start = kv_tile_meta[kvt_k, cutlass.Int32(0)]
                    k_off = cute.domain_offset((k_tok_start, cutlass.Int32(0)), k_head_tma)
                    tiled_k = cute.local_tile(k_off, (self.bn, self.head_dim), (None, None))
                    k_smem_p, k_gmem_p = cpasync.tma_partition(
                        k_tma_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_k, 0, 2),
                        cute.group_modes(tiled_k, 0, 2),
                    )
                    kh = k_producer.acquire_and_advance()
                    cute.copy(k_tma_atom, k_gmem_p[(None, 0, 0)], k_smem_p[(None, kh.index)], tma_bar_ptr=kh.barrier)
                    kh.commit()
                    kvt_k = kvt_k + cutlass.Int32(1)
            elif warp_idx == cutlass.Int32(1):
                kvt_v = kv_start
                while kvt_v < kv_end:
                    k_tok_start = kv_tile_meta[kvt_v, cutlass.Int32(0)]
                    v_off = cute.domain_offset((cutlass.Int32(0), k_tok_start), v_head_tma)
                    tiled_v = cute.local_tile(v_off, (self.head_dim, self.bn), (None, None))
                    v_smem_p, v_gmem_p = cpasync.tma_partition(
                        v_tma_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(s_v, 0, 2),
                        cute.group_modes(tiled_v, 0, 2),
                    )
                    vh = v_producer.acquire_and_advance()
                    cute.copy(v_tma_atom, v_gmem_p[(None, 0, 0)], v_smem_p[(None, vh.index)], tma_bar_ptr=vh.barrier)
                    vh.commit()
                    kvt_v = kvt_v + cutlass.Int32(1)
        else:
            # Math Warpgroup (128 threads): KV-Outer WGMMA + exact masking + atomic-free online softmax.
            wg_tidx = tidx - cutlass.Int32(THREADS_PER_WARP_GROUP)
            wg_warp = wg_tidx >> cutlass.Int32(5)
            lane = wg_tidx & cutlass.Int32(31)
            group_id = lane >> cutlass.Int32(2)
            tid_in_grp = lane & cutlass.Int32(3)
            m0 = wg_warp * cutlass.Int32(16) + group_id
            m1 = m0 + cutlass.Int32(8)
            wg_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS_PER_WARP_GROUP)

            qk_thr = qk_mma.get_slice(wg_tidx)
            pv_thr = pv_mma.get_slice(wg_tidx)
            q_frag = qk_thr.make_fragment_A(qk_thr.partition_A(s_q_2d))
            k_frag_staged = qk_thr.make_fragment_B(qk_thr.partition_B(s_k))
            v_frag_staged = pv_thr.make_fragment_B(pv_thr.partition_B(s_v))
            acc_s = qk_thr.make_fragment_C(qk_thr.partition_shape_C((self.bm, self.bn)))
            acc_o = pv_thr.make_fragment_C(pv_thr.partition_shape_C((self.bm, self.head_dim)))

            neg_inf = cutlass.Float32(_NEG_INF)
            zero_f32 = cutlass.Float32(0.0)
            one_f32 = cutlass.Float32(1.0)
            zero_bf16 = cutlass.BFloat16(0.0)

            kvt = kv_start
            while kvt < kv_end:
                k_tok_len = kv_tile_meta[kvt, cutlass.Int32(1)]
                k_local_start = kv_tile_meta[kvt, cutlass.Int32(2)]
                edge_start = kv_tile_meta[kvt, cutlass.Int32(3)]
                edge_end = kv_tile_meta[kvt, cutlass.Int32(4)]

                kh = k_consumer.wait_and_advance()
                vh = v_consumer.wait_and_advance()
                k_frag = k_frag_staged[(None, None, None, kh.index)]
                v_frag = v_frag_staged[(None, None, None, vh.index)]

                # === INNER LOOP: iterate over hitting Q tiles & GQA query heads ===
                e = edge_start
                while e < edge_end:
                    qt_idx = edge_q_tile[e]
                    q_tok_start = q_tile_meta[qt_idx, cutlass.Int32(0)]
                    q_tok_len = q_tile_meta[qt_idx, cutlass.Int32(1)]
                    q_causal_start = q_tile_meta[qt_idx, cutlass.Int32(2)]

                    if wg_tidx < cutlass.Int32(self.bm):
                        s_mask[wg_tidx] = edge_masks[e, wg_tidx]
                    wg_bar.sync()
                    mask_m0 = s_mask[m0]
                    mask_m1 = s_mask[m1]
                    q_pos0 = q_causal_start + m0
                    q_pos1 = q_causal_start + m1

                    for g_idx in cutlass.range_constexpr(self.gqa_group):
                        h_q = h_kv * cutlass.Int32(self.gqa_group) + cutlass.Int32(g_idx)

                        # Coalesced Q load: 16 consecutive threads per row (8 rows/step x 8 steps) -> 100% cache-line coalesced!
                        thr_row_in_grp = wg_tidx >> cutlass.Int32(4)  # 0..7
                        thr_d_grp = wg_tidx & cutlass.Int32(15)  # 0..15
                        elems_per_thr_d = self.head_dim // 16  # 8 for D=128, 4 for D=64
                        for r_step in cutlass.range_constexpr(self.bm // 8):
                            m_load = cutlass.Int32(r_step * 8) + thr_row_in_grp
                            q_row_g = q_tok_start + m_load
                            if m_load < q_tok_len:
                                for di in cutlass.range_constexpr(elems_per_thr_d):
                                    d_i = cutlass.Int32(di * 16) + thr_d_grp
                                    s_q_2d[m_load, d_i] = q_in[q_row_g, h_q, d_i]
                            else:
                                for di in cutlass.range_constexpr(elems_per_thr_d):
                                    d_i = cutlass.Int32(di * 16) + thr_d_grp
                                    s_q_2d[m_load, d_i] = zero_bf16
                        cute.arch.fence_view_async_shared()
                        wg_bar.sync()

                        # WGMMA 1: acc_s = Q @ K^T [64, 64]
                        warpgroup.fence()
                        for k_blk in cutlass.range_constexpr(cute.size(q_frag, mode=[2])):
                            qk_mma.set(warpgroup.Field.ACCUMULATE, k_blk != 0)
                            cute.gemm(qk_mma, acc_s, q_frag[None, None, k_blk], k_frag[None, None, k_blk], acc_s)
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)

                        # Apply scale*log2(e), exact per-query sub-block mask, and causal mask + row max.
                        row_max0 = neg_inf
                        row_max1 = neg_inf
                        for no in cutlass.range_constexpr(self.bn // 8):
                            for ni in cutlass.range_constexpr(2):
                                n_col = cutlass.Int32(no * 8 + ni) + tid_in_grp * cutlass.Int32(2)
                                sub_idx = n_col >> cutlass.Int32(self.block_shift)
                                sub_bit_m = cutlass.Int32(1) << sub_idx
                                k_in_range = n_col < k_tok_len
                                k_loc_pos = k_local_start + n_col

                                ok0 = k_in_range & (m0 < q_tok_len) & ((mask_m0 & sub_bit_m) != cutlass.Int32(0))
                                ok1 = k_in_range & (m1 < q_tok_len) & ((mask_m1 & sub_bit_m) != cutlass.Int32(0))
                                if cutlass.const_expr(self.causal):
                                    ok0 = ok0 & (k_loc_pos <= q_pos0)
                                    ok1 = ok1 & (k_loc_pos <= q_pos1)

                                s0 = acc_s[((ni, 0, no), 0, 0)] * sm_scale_log2 if ok0 else neg_inf
                                s1 = acc_s[((ni, 1, no), 0, 0)] * sm_scale_log2 if ok1 else neg_inf
                                acc_s[((ni, 0, no), 0, 0)] = s0
                                acc_s[((ni, 1, no), 0, 0)] = s1
                                row_max0 = _fmax_f32(row_max0, s0)
                                row_max1 = _fmax_f32(row_max1, s1)

                        row_max0 = _fmax_f32(row_max0, cute.arch.shuffle_sync_bfly(row_max0, offset=1))
                        row_max0 = _fmax_f32(row_max0, cute.arch.shuffle_sync_bfly(row_max0, offset=2))
                        row_max1 = _fmax_f32(row_max1, cute.arch.shuffle_sync_bfly(row_max1, offset=1))
                        row_max1 = _fmax_f32(row_max1, cute.arch.shuffle_sync_bfly(row_max1, offset=2))

                        has0 = row_max0 > neg_inf
                        has1 = row_max1 > neg_inf
                        row_sum0 = zero_f32
                        row_sum1 = zero_f32
                        for no in cutlass.range_constexpr(self.bn // 8):
                            for ni in cutlass.range_constexpr(2):
                                s0 = acc_s[((ni, 0, no), 0, 0)]
                                s1 = acc_s[((ni, 1, no), 0, 0)]
                                p0 = _exp2_f32(s0 - row_max0) if (has0 & (s0 > neg_inf)) else zero_f32
                                p1 = _exp2_f32(s1 - row_max1) if (has1 & (s1 > neg_inf)) else zero_f32
                                acc_s[((ni, 0, no), 0, 0)] = p0
                                acc_s[((ni, 1, no), 0, 0)] = p1
                                row_sum0 = row_sum0 + p0
                                row_sum1 = row_sum1 + p1

                        row_sum0 = row_sum0 + cute.arch.shuffle_sync_bfly(row_sum0, offset=1)
                        row_sum0 = row_sum0 + cute.arch.shuffle_sync_bfly(row_sum0, offset=2)
                        row_sum1 = row_sum1 + cute.arch.shuffle_sync_bfly(row_sum1, offset=1)
                        row_sum1 = row_sum1 + cute.arch.shuffle_sync_bfly(row_sum1, offset=2)

                        # WGMMA 2: acc_o = P_bf16 @ V [64, D] (in-register RS WGMMA)
                        p_frag = self._make_p_operand(acc_s, pv_mma.tv_layout_A)
                        warpgroup.fence()
                        for k_blk in cutlass.range_constexpr(cute.size(p_frag, mode=[2])):
                            pv_mma.set(warpgroup.Field.ACCUMULATE, k_blk != 0)
                            cute.gemm(pv_mma, acc_o, p_frag[None, None, k_blk], v_frag[None, None, k_blk], acc_o)
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)

                        # Atomic-free online softmax merge into L2-contiguous private (shard_id, h_q, q_row, d) slot.
                        if has0 & (m0 < q_tok_len):
                            qg0 = q_tok_start + m0
                            lse_prev0 = partial_lse[shard_id, h_q, qg0]
                            lse_tile0 = row_max0 + _log2_f32(row_sum0)
                            if lse_prev0 == neg_inf:
                                inv_l0 = one_f32 / row_sum0
                                for do in cutlass.range_constexpr(self.head_dim // 8):
                                    for di in cutlass.range_constexpr(2):
                                        d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                        partial_o[shard_id, h_q, qg0, d_col] = acc_o[((di, 0, do), 0, 0)] * inv_l0
                                if tid_in_grp == cutlass.Int32(0):
                                    partial_lse[shard_id, h_q, qg0] = lse_tile0
                            else:
                                lse_hi0 = _fmax_f32(lse_prev0, lse_tile0)
                                lse_lo0 = lse_prev0 + lse_tile0 - lse_hi0
                                lse_new0 = lse_hi0 + _log2_f32(one_f32 + _exp2_f32(lse_lo0 - lse_hi0))
                                alpha0 = _exp2_f32(lse_prev0 - lse_new0)
                                beta0 = _exp2_f32(row_max0 - lse_new0)
                                for do in cutlass.range_constexpr(self.head_dim // 8):
                                    for di in cutlass.range_constexpr(2):
                                        d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                        prev_v = partial_o[shard_id, h_q, qg0, d_col]
                                        partial_o[shard_id, h_q, qg0, d_col] = (
                                            alpha0 * prev_v + beta0 * acc_o[((di, 0, do), 0, 0)]
                                        )
                                if tid_in_grp == cutlass.Int32(0):
                                    partial_lse[shard_id, h_q, qg0] = lse_new0

                        if has1 & (m1 < q_tok_len):
                            qg1 = q_tok_start + m1
                            lse_prev1 = partial_lse[shard_id, h_q, qg1]
                            lse_tile1 = row_max1 + _log2_f32(row_sum1)
                            if lse_prev1 == neg_inf:
                                inv_l1 = one_f32 / row_sum1
                                for do in cutlass.range_constexpr(self.head_dim // 8):
                                    for di in cutlass.range_constexpr(2):
                                        d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                        partial_o[shard_id, h_q, qg1, d_col] = acc_o[((di, 1, do), 0, 0)] * inv_l1
                                if tid_in_grp == cutlass.Int32(0):
                                    partial_lse[shard_id, h_q, qg1] = lse_tile1
                            else:
                                lse_hi1 = _fmax_f32(lse_prev1, lse_tile1)
                                lse_lo1 = lse_prev1 + lse_tile1 - lse_hi1
                                lse_new1 = lse_hi1 + _log2_f32(one_f32 + _exp2_f32(lse_lo1 - lse_hi1))
                                alpha1 = _exp2_f32(lse_prev1 - lse_new1)
                                beta1 = _exp2_f32(row_max1 - lse_new1)
                                for do in cutlass.range_constexpr(self.head_dim // 8):
                                    for di in cutlass.range_constexpr(2):
                                        d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                        prev_v = partial_o[shard_id, h_q, qg1, d_col]
                                        partial_o[shard_id, h_q, qg1, d_col] = (
                                            alpha1 * prev_v + beta1 * acc_o[((di, 1, do), 0, 0)]
                                        )
                                if tid_in_grp == cutlass.Int32(0):
                                    partial_lse[shard_id, h_q, qg1] = lse_new1

                        wg_bar.sync()

                    e = e + cutlass.Int32(1)
                kh.release()
                vh.release()
                kvt = kvt + cutlass.Int32(1)


class Sm90KvOuterPhase2MergeKernel:
    """Hopper SM90a pure-Python CuTeDSL atomic-free Phase 2 LSE merge kernel."""

    def __init__(self, *, head_dim: int, return_lse: bool):
        self.head_dim = head_dim
        self.return_lse = return_lse
        self.q_per_cta = 4
        self.threads_per_cta = 128

    @cute.jit
    def __call__(
        self,
        partial_o: cute.Tensor,  # [S, T_q, H_q, D] f32
        partial_lse: cute.Tensor,  # [S, T_q, H_q] f32
        out: cute.Tensor,  # [T_q, H_q, D] bf16
        lse_out: cute.Tensor,  # [T_q, H_q] f32
        num_splits: cutlass.Int32,
        total_queries: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        num_q_blocks = (total_queries + cutlass.Int32(self.q_per_cta - 1)) // cutlass.Int32(self.q_per_cta)
        self.kernel(
            partial_o,
            partial_lse,
            out,
            lse_out,
            num_splits,
            total_queries,
        ).launch(
            grid=(num_q_blocks, num_q_heads, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=0,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_o: cute.Tensor,
        partial_lse: cute.Tensor,
        out: cute.Tensor,
        lse_out: cute.Tensor,
        num_splits: cutlass.Int32,
        total_queries: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        q_blk, h_q, _ = cute.arch.block_idx()
        warp = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        q_idx = q_blk * cutlass.Int32(self.q_per_cta) + warp

        if q_idx < total_queries:
            neg_inf = cutlass.Float32(_NEG_INF)
            zero_f32 = cutlass.Float32(0.0)
            elems_per_lane = self.head_dim // 32

            # Pass 1: find max_lse across all shards.
            max_lse = neg_inf
            s = cutlass.Int32(0)
            while s < num_splits:
                v_lse = partial_lse[s, h_q, q_idx]
                max_lse = _fmax_f32(max_lse, v_lse)
                s = s + cutlass.Int32(1)

            if max_lse == neg_inf:
                zero_bf16 = cutlass.BFloat16(0.0)
                for r in cutlass.range_constexpr(elems_per_lane):
                    d = lane + cutlass.Int32(r * 32)
                    out[q_idx, h_q, d] = zero_bf16
                if cutlass.const_expr(self.return_lse):
                    if lane == cutlass.Int32(0):
                        lse_out[q_idx, h_q] = neg_inf
            else:
                # Pass 2: sum exp2(lse_s - max_lse) -> exact global lse_final (base-2).
                denom = zero_f32
                s = cutlass.Int32(0)
                while s < num_splits:
                    v_lse = partial_lse[s, h_q, q_idx]
                    if v_lse > neg_inf:
                        denom = denom + _exp2_f32(v_lse - max_lse)
                    s = s + cutlass.Int32(1)
                lse_final = max_lse + _log2_f32(denom)

                # Pass 3: weighted sum of partial_o across shards into register accumulators.
                acc = cute.make_rmem_tensor(cute.make_layout((elems_per_lane,)), cutlass.Float32)
                for r in cutlass.range_constexpr(elems_per_lane):
                    acc[r] = zero_f32
                s = cutlass.Int32(0)
                while s < num_splits:
                    v_lse = partial_lse[s, h_q, q_idx]
                    if v_lse > neg_inf:
                        w = _exp2_f32(v_lse - lse_final)
                        for r in cutlass.range_constexpr(elems_per_lane):
                            d = lane + cutlass.Int32(r * 32)
                            acc[r] = acc[r] + w * partial_o[s, h_q, q_idx, d]
                    s = s + cutlass.Int32(1)

                for r in cutlass.range_constexpr(elems_per_lane):
                    d = lane + cutlass.Int32(r * 32)
                    out[q_idx, h_q, d] = cutlass.BFloat16(acc[r])
                if cutlass.const_expr(self.return_lse):
                    if lane == cutlass.Int32(0):
                        lse_out[q_idx, h_q] = lse_final * cutlass.Float32(_LN2)


def _get_compiled_phase1(head_dim: int, block_size: int, gqa_group: int, causal: bool):
    key = (head_dim, block_size, gqa_group, causal)
    compiled = _compiled_phase1_cache.get(key)
    if compiled is not None:
        return compiled
    kernel = Sm90KvOuterPhase1Kernel(head_dim=head_dim, block_size=block_size, gqa_group=gqa_group, causal=causal)
    q_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    k_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    v_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    shard_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
    kv_meta_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), 5), stride_order=(1, 0), assumed_align=4)
    q_meta_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), 3), stride_order=(1, 0), assumed_align=4)
    edge_qt_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
    edge_mask_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), _BM_Q), stride_order=(1, 0), assumed_align=4)
    po_fake = make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(), cute.sym_int(), cute.sym_int(), head_dim), stride_order=(3, 2, 1, 0), assumed_align=16
    )
    plse_fake = make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(), cute.sym_int(), cute.sym_int()), stride_order=(2, 1, 0), assumed_align=4
    )
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile[(cute.GPUArch(TARGET_ARCH), cute.EnableTVMFFI(True))](
        kernel,
        q_fake,
        k_fake,
        v_fake,
        shard_fake,
        kv_meta_fake,
        q_meta_fake,
        edge_qt_fake,
        edge_mask_fake,
        po_fake,
        plse_fake,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(64),
        cutlass.Float32(1.0),
        stream_fake,
    )
    _compiled_phase1_cache[key] = compiled
    return compiled


def _get_compiled_phase2(head_dim: int, return_lse: bool):
    key = (head_dim, return_lse)
    compiled = _compiled_phase2_cache.get(key)
    if compiled is not None:
        return compiled
    kernel = Sm90KvOuterPhase2MergeKernel(head_dim=head_dim, return_lse=return_lse)
    po_fake = make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(), cute.sym_int(), cute.sym_int(), head_dim), stride_order=(3, 2, 1, 0), assumed_align=16
    )
    plse_fake = make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(), cute.sym_int(), cute.sym_int()), stride_order=(2, 1, 0), assumed_align=4
    )
    out_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    lse_fake = make_fake_compact_tensor(cutlass.Float32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=4)
    stream_fake = make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile[(cute.GPUArch(TARGET_ARCH), cute.EnableTVMFFI(True))](
        kernel,
        po_fake,
        plse_fake,
        out_fake,
        lse_fake,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        stream_fake,
    )
    _compiled_phase2_cache[key] = compiled
    return compiled


@torch.no_grad()
def sm90_kv_outer_sparse_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor | BlockIndexerResult,
    *,
    cu_seqlens_q: torch.Tensor | Sequence[int] | None = None,
    cu_seqlens_k: torch.Tensor | Sequence[int] | None = None,
    block_size: int | None = None,
    q_causal_offsets: torch.Tensor | Sequence[int] | None = None,
    sm_scale: float | None = None,
    causal: bool = True,
    num_splits: int | None = None,
    schedule: KvOuterSchedule | None = None,
    workspace: KvOuterWorkspace | None = None,
    return_lse: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Two-phase atomic-free Hopper SM90 KV-Outer exact block-sparse attention.

    Accepts either raw ``block_ids`` (``[T_q, top_k]`` int32) or a Stage A
    ``BlockIndexerResult`` (automatically inheriting ``plan`` geometry and supporting
    cross-layer IndexShare/IndexCache results with zero overhead).
    """

    if isinstance(block_ids, BlockIndexerResult):
        idx_res = block_ids
        block_ids_t = idx_res.block_ids
        if block_size is None:
            block_size = idx_res.plan.block_size
        if cu_seqlens_q is None:
            cu_seqlens_q = idx_res.plan.cu_seqlens_q
        if cu_seqlens_k is None:
            cu_seqlens_k = tuple(x * idx_res.plan.block_size for x in idx_res.plan.cu_seqlens_k)
        if q_causal_offsets is None:
            q_causal_offsets = idx_res.plan.q_causal_offsets
    else:
        block_ids_t = block_ids

    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q, k, v must be 3D packed THD tensors [T, H, D]")
    T_q, H_q, D = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    T_k, H_kv, D_k = int(k.shape[0]), int(k.shape[1]), int(k.shape[2])
    if D != D_k or v.shape != k.shape:
        raise ValueError("k and v must match shapes and head_dim of q")
    if D not in (64, 128):
        raise ValueError(f"SM90 KV-Outer sparse attention supports D in (64, 128), got D={D}")
    if H_q < H_kv or H_q % H_kv != 0:
        raise ValueError(f"H_q={H_q} must be a positive multiple of H_kv={H_kv}")
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not t.is_cuda or t.device != q.device or t.dtype != torch.bfloat16 or not t.is_contiguous():
            raise ValueError(f"{name} must be a contiguous BF16 CUDA tensor on {q.device}")

    if sm_scale is None:
        sm_scale = D**-0.5
    if isinstance(sm_scale, bool) or not isinstance(sm_scale, (int, float)) or not math.isfinite(sm_scale):
        raise ValueError("sm_scale must be finite")

    _require_sm90_environment(q.device)

    if schedule is None:
        if block_size is None:
            raise ValueError("block_size is required when schedule and BlockIndexerResult are not provided")
        if cu_seqlens_q is None:
            cu_seqlens_q = (0, T_q)
        if cu_seqlens_k is None:
            cu_seqlens_k = (0, T_k)
        if num_splits is None:
            # Auto-select KV splits to saturate H20 SMs for both long-context decode and prefill.
            target_ctas = 78
            num_splits = max(1, min(32, (target_ctas + H_kv - 1) // H_kv))
            if T_q >= 8192:
                num_splits = min(num_splits, 8)
        schedule = build_kv_outer_schedule(
            block_ids_t,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            block_size=block_size,
            q_causal_offsets=q_causal_offsets,
            num_splits=num_splits,
        )

    eff_splits = schedule.num_splits
    if workspace is None:
        workspace = KvOuterWorkspace.allocate(
            max_splits=eff_splits,
            total_queries=T_q,
            num_q_heads=H_q,
            head_dim=D,
            device=q.device,
        )
    else:
        if (
            workspace.max_splits < eff_splits
            or workspace.total_queries != T_q
            or workspace.num_q_heads != H_q
            or workspace.head_dim != D
            or workspace.device != q.device
        ):
            raise ValueError("workspace dimensions or device do not match inputs/schedule")

    po_view = workspace.partial_o[:eff_splits]
    plse_view = workspace.partial_lse[:eff_splits]
    plse_view.fill_(_NEG_INF)

    if schedule.num_active_kv_tiles > 0:
        phase1 = _get_compiled_phase1(D, schedule.block_size, H_q // H_kv, bool(causal))
        phase1(
            q,
            k,
            v,
            schedule.shard_kv_offsets,
            schedule.kv_tile_meta,
            schedule.q_tile_meta,
            schedule.edge_q_tile,
            schedule.edge_masks,
            po_view,
            plse_view,
            cutlass.Int32(eff_splits),
            cutlass.Int32(H_kv),
            cutlass.Int32(T_k),
            cutlass.Float32(float(sm_scale) * _LOG2E),
        )

    phase2 = _get_compiled_phase2(D, bool(return_lse))
    phase2(
        po_view,
        plse_view,
        workspace.out,
        workspace.lse,
        cutlass.Int32(eff_splits),
        cutlass.Int32(T_q),
        cutlass.Int32(H_q),
    )

    if return_lse:
        return workspace.out, workspace.lse
    return workspace.out


@torch.no_grad()
def reference_block_sparse_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    *,
    cu_seqlens_q: Sequence[int],
    cu_seqlens_k: Sequence[int],
    block_size: int,
    q_causal_offsets: Sequence[int] | None = None,
    sm_scale: float | None = None,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 PyTorch reference for packed block-sparse attention."""

    device = q.device
    T_q, H_q, D = q.shape
    H_kv = k.shape[1]
    group = H_q // H_kv
    scale = (D**-0.5) if sm_scale is None else float(sm_scale)
    offsets = (0,) * (len(cu_seqlens_q) - 1) if q_causal_offsets is None else tuple(q_causal_offsets)

    out = torch.zeros((T_q, H_q, D), dtype=torch.float32, device=device)
    lse = torch.full((T_q, H_q), _NEG_INF, dtype=torch.float32, device=device)

    for seq in range(len(cu_seqlens_q) - 1):
        qs, qe = cu_seqlens_q[seq], cu_seqlens_q[seq + 1]
        ks, ke = cu_seqlens_k[seq], cu_seqlens_k[seq + 1]
        k_len = ke - ks
        off = offsets[seq]
        k_seq = k[ks:ke].float().repeat_interleave(group, dim=1)  # [Lk, H_q, D]
        v_seq = v[ks:ke].float().repeat_interleave(group, dim=1)
        for r in range(qe - qs):
            q_glob = qs + r
            q_pos = off + r
            bids = block_ids[q_glob]
            valid_bids = torch.unique(bids[bids >= 0])
            if valid_bids.numel() == 0:
                continue
            tok_parts = []
            for bid in valid_bids.tolist():
                t0 = bid * block_size
                t1 = min(k_len, t0 + block_size)
                if causal:
                    t1 = min(t1, q_pos + 1)
                if t1 > t0:
                    tok_parts.append(torch.arange(t0, t1, device=device))
            if not tok_parts:
                continue
            toks = torch.cat(tok_parts, dim=0)
            q_row = q[q_glob].float()  # [H_q, D]
            k_sel = k_seq[toks]  # [M, H_q, D]
            v_sel = v_seq[toks]  # [M, H_q, D]
            logits = torch.einsum("hd,mhd->hm", q_row, k_sel) * scale
            m = logits.max(dim=-1, keepdim=True).values
            ex = torch.exp(logits - m)
            s = ex.sum(dim=-1, keepdim=True)
            out[q_glob] = torch.einsum("hm,mhd->hd", ex / s, v_sel)
            lse[q_glob] = (m + torch.log(s)).squeeze(-1)

    return out.to(torch.bfloat16), lse


__all__ = [
    "KvOuterSchedule",
    "KvOuterWorkspace",
    "Sm90KvOuterPhase1Kernel",
    "Sm90KvOuterPhase2MergeKernel",
    "build_kv_outer_schedule",
    "reference_block_sparse_attn",
    "sm90_kv_outer_sparse_attn",
]
