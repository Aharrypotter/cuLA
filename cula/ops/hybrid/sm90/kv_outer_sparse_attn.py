# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Hopper SM90 pure-Python CuTeDSL KV-Outer two-phase atomic-free block-sparse attention (Stage B).

Consumes Stage A's per-query Top-K block indices (``block_ids: [T_q, top_k]``) and
computes exact block-sparse attention using two specialized Hopper SM90a pure-Python
CuTeDSL fast paths, both sharing the atomic-free Phase 2 LSE merge kernel:

1. **Long-Context Prefill (``Sm90KvOuterPhase1Kernel`` — 3-Warp TMA K/V/Q + Coalesced partial_o)**:
   - GPU-vectorized inverted schedule (``build_kv_outer_schedule``) maps active 64-token KV tiles
     to hitting 64-token Q tiles with compact per-query sub-block bitmasks (exact for
     ``block_size in {4, 8, 16, 32, 64}``) and partitions active KV tiles into ``num_splits``
     disjoint KV shards.
   - 256-thread warp-specialized CTA: Producer WG 0 runs 3 parallel 2-stage ``PipelineTmaAsync``
     streams (warp 0 loads ``K[64, D]``, warp 1 loads ``V[D, 64]``, warp 2 prefetches ``Q[64, D]``);
     Math WG 1 runs ``S = Q @ K^T`` (SS WGMMA), exact sub-block + causal masking, in-register
     ``P_bf16 @ V`` (RS WGMMA), and SMEM-staged 100%-coalesced warp-wide online-softmax merge into
     L2-contiguous private ``partial_O[shard, h_q, q, d]`` / ``partial_LSE[shard, h_q, q]``.
   - Multi-GQA-group grid ``(num_splits, H_kv, gqa_blocks)`` saturates all 78 H20 SMs while
     preserving GQA KV reuse.

2. **Long-Context Decode Fast-Path (``Sm90KvOuterDecodeTmaKernel`` / ``Sm90KvOuterDecodeGatherKernel``)**:
   - Zero inverted-schedule build overhead (consumes ``block_ids[T_q, top_k]`` directly!).
   - Packs all ``G = H_q // H_kv`` GQA query heads of each decode token into rows ``0..G-1`` of
     ONE resident ``s_q[64, D]`` SMEM tile -> computes ALL GQA heads in a single WGMMA!
   - Keeps ``acc_o`` (``[64, D]`` FP32), ``m_run``, and ``l_run`` 100% in registers across the
     entire KV split loop (zero ``partial_O`` HBM read-modify-write inside the loop!), writing
     ``partial_O`` / ``partial_LSE`` ONCE at CTA epilogue.

3. **Atomic-Free Phase 2 LSE Merge (``Sm90KvOuterPhase2MergeKernel``)**:
   - Pure CuTeDSL SM90 parallel reduction across ``num_splits`` shards with zero atomics and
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
_compiled_phase1_cache: dict[tuple[int, int, int, int, bool], object] = {}
_compiled_split_kv_prefill_cache: dict[tuple[int, int, int, bool, bool], object] = {}
_compiled_decode_tma_cache: dict[tuple[int, int, bool], object] = {}
_compiled_decode_gather_cache: dict[tuple[int, int, int, bool], object] = {}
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


@cute.jit
def _make_p_operand(acc_s, operand_layout_tv):
    a_layout = _convert_c_layout_to_a_layout(acc_s.layout, operand_layout_tv.shape[1])
    operand = cute.make_rmem_tensor_like(a_layout, cutlass.BFloat16)
    operand_as_acc = cute.make_tensor(operand.iterator, acc_s.layout)
    operand_as_acc.store(acc_s.load().to(cutlass.BFloat16))
    return operand


@dataclass(frozen=True, slots=True)
class KvOuterSchedule:
    """Device-resident inverted KV-tile -> Q-tile schedule for atomic-free KV-Outer Prefill."""

    block_size: int
    num_splits: int
    total_queries: int
    total_keys: int
    num_active_kv_tiles: int
    num_edges: int
    shard_kv_offsets: torch.Tensor
    kv_tile_meta: torch.Tensor
    q_tile_meta: torch.Tensor
    edge_q_tile: torch.Tensor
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
    """Build the GPU-resident inverted KV-tile -> Q-tile schedule from Stage A ``block_ids``."""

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

    if num_splits == 1 or num_active_kv == 0:
        shard_offsets = torch.tensor([0, num_active_kv], dtype=torch.int32, device=device)
        eff_splits = 1
    else:
        eff_splits = min(num_splits, num_active_kv)
        targets = torch.linspace(0, num_edges, eff_splits + 1, device=device)[1:-1]
        split_pts = torch.searchsorted(edge_ends.to(torch.float32), targets, right=False).to(torch.int32)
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
    _decode_meta: torch.Tensor | None = None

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
            _decode_meta=None,
        )

    def prepare_decode_meta(
        self,
        cu_seqlens_q: tuple[int, ...],
        cu_seqlens_k: tuple[int, ...],
        q_causal_offsets: tuple[int, ...],
    ) -> torch.Tensor:
        """Pre-materialize ``[T_q, 3]`` decode metadata on device (CUDA Graph safe)."""

        rows: list[tuple[int, int, int]] = []
        for seq in range(len(cu_seqlens_q) - 1):
            qs, qe = cu_seqlens_q[seq], cu_seqlens_q[seq + 1]
            ks, ke = cu_seqlens_k[seq], cu_seqlens_k[seq + 1]
            k_len = ke - ks
            off = q_causal_offsets[seq]
            for r in range(qe - qs):
                rows.append((ks, k_len, off + r))
        self._decode_meta = torch.tensor(rows, dtype=torch.int32, device=self.device).contiguous()
        return self._decode_meta


@dataclass(frozen=True, slots=True)
class SplitKvPrefillSchedule:
    """Device-resident Q-tile -> hitting KV-tiles CSR schedule for in-register Split-KV Prefill."""

    block_size: int
    total_queries: int
    total_keys: int
    num_q_tiles: int
    num_edges: int
    # [num_q_tiles, 5] int32: (q_tok_start, q_tok_len, q_causal_start, edge_start, edge_end)
    q_tile_meta: torch.Tensor
    # [num_edges, 3] int32: (k_tok_start, k_tok_len, k_local_tok_start)
    edge_kv_meta: torch.Tensor
    # [num_edges, 64] int32: per-query sub-block bitmask
    edge_masks: torch.Tensor


@torch.no_grad()
def build_split_kv_prefill_schedule(
    block_ids: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor | Sequence[int],
    cu_seqlens_k: torch.Tensor | Sequence[int],
    block_size: int,
    q_causal_offsets: torch.Tensor | Sequence[int] | None = None,
) -> SplitKvPrefillSchedule:
    """Build GPU-vectorized Q-tile -> sorted KV-tile CSR schedule with exact per-query bitmasks."""

    if block_size not in (4, 8, 16, 32, 64):
        raise ValueError(f"Split-KV Prefill supports block_size in (4, 8, 16, 32, 64), got {block_size}")
    cu_q = as_boundaries(cu_seqlens_q, name="cu_seqlens_q")
    cu_k = as_boundaries(cu_seqlens_k, name="cu_seqlens_k")
    batch = len(cu_q) - 1
    total_q = cu_q[-1]
    total_k = cu_k[-1]
    offsets = (
        (0,) * batch
        if q_causal_offsets is None
        else _as_nonnegative(q_causal_offsets, entries=batch, name="q_causal_offsets")
    )
    device = block_ids.device
    subs_per_tile = _BN_KV // block_size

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

        seq_qt_base = len(q_tile_rows)
        n_q_tiles = (q_len + _BM_Q - 1) // _BM_Q
        for qt_loc in range(n_q_tiles):
            loc_q = qt_loc * _BM_Q
            q_tile_rows.append((qs + loc_q, min(_BM_Q, q_len - loc_q), off + loc_q))
        idx_seq = torch.arange(q_len, dtype=torch.int64, device=device)
        q_row_to_tile[qs:qe] = seq_qt_base + (idx_seq // _BM_Q)
        q_row_in_tile[qs:qe] = idx_seq % _BM_Q
        q_row_seq[qs:qe] = seq

    num_q_tiles = len(q_tile_rows)
    qt_base_t = torch.tensor(q_tile_rows, dtype=torch.int32, device=device)
    seq_k_start_t = torch.tensor(seq_k_starts, dtype=torch.int64, device=device)
    seq_k_len_t = torch.tensor(seq_k_lens, dtype=torch.int64, device=device)
    seq_kv_base_t = torch.tensor(seq_kv_bases, dtype=torch.int64, device=device)
    seq_max_kvt_t = torch.tensor(seq_max_kvts, dtype=torch.int64, device=device)
    total_kv_tiles = max(1, kv_base_acc)

    valid_mask = block_ids >= 0
    if not bool(valid_mask.any()):
        zeros = torch.zeros((num_q_tiles, 2), dtype=torch.int32, device=device)
        return SplitKvPrefillSchedule(
            block_size=block_size,
            total_queries=total_q,
            total_keys=total_k,
            num_q_tiles=num_q_tiles,
            num_edges=0,
            q_tile_meta=torch.cat([qt_base_t, zeros], dim=1).contiguous(),
            edge_kv_meta=torch.empty((0, 3), dtype=torch.int32, device=device),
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

    glob_qt = q_row_to_tile[nz_q]
    glob_kvt = seq_kv_base_t[nz_seq] + loc_kvt
    q_in_t = q_row_in_tile[nz_q]

    # Sort by (glob_qt outer, glob_kvt inner)
    stride_k = total_kv_tiles + 1
    edge_keys = glob_qt * stride_k + glob_kvt
    uniq_keys, inv_edge = torch.unique(edge_keys, sorted=True, return_inverse=True)
    num_edges = int(uniq_keys.numel())
    edge_qt = uniq_keys // stride_k
    edge_kvt = uniq_keys % stride_k

    # Deduplicated exact bitmask [num_edges, 64]
    bit_key = (inv_edge * _BM_Q + q_in_t) * subs_per_tile + sub_bit
    uniq_bit_key = torch.unique(bit_key, sorted=False)
    u_sub = uniq_bit_key % subs_per_tile
    u_slot = uniq_bit_key // subs_per_tile
    edge_masks_flat = torch.zeros(num_edges * _BM_Q, dtype=torch.int32, device=device)
    edge_masks_flat.scatter_add_(0, u_slot, (torch.ones_like(u_sub, dtype=torch.int32) << u_sub.to(torch.int32)))
    edge_masks = edge_masks_flat.view(num_edges, _BM_Q).contiguous()

    # Per-Q-tile CSR offsets [num_q_tiles]
    qt_counts = torch.zeros(num_q_tiles, dtype=torch.int32, device=device)
    uniq_qt, cnts = torch.unique_consecutive(edge_qt, return_counts=True)
    qt_counts[uniq_qt] = cnts.to(torch.int32)
    qt_ends = torch.cumsum(qt_counts, dim=0, dtype=torch.int32)
    qt_starts = qt_ends - qt_counts
    q_tile_meta = torch.cat([qt_base_t, qt_starts.unsqueeze(1), qt_ends.unsqueeze(1)], dim=1).contiguous()

    # Edge KV metadata [num_edges, 3]: (k_tok_start, k_tok_len, k_local_tok_start)
    e_seq = torch.searchsorted(seq_kv_base_t, edge_kvt, right=True) - 1
    e_loc_kvt = edge_kvt - seq_kv_base_t[e_seq]
    e_loc_tok = e_loc_kvt * _BN_KV
    e_tok_start = (seq_k_start_t[e_seq] + e_loc_tok).to(torch.int32)
    e_tok_len = (seq_k_len_t[e_seq] - e_loc_tok).clamp(max=_BN_KV).to(torch.int32)
    edge_kv_meta = torch.stack([e_tok_start, e_tok_len, e_loc_tok.to(torch.int32)], dim=1).contiguous()

    return SplitKvPrefillSchedule(
        block_size=block_size,
        total_queries=total_q,
        total_keys=total_k,
        num_q_tiles=num_q_tiles,
        num_edges=num_edges,
        q_tile_meta=q_tile_meta,
        edge_kv_meta=edge_kv_meta,
        edge_masks=edge_masks,
    )


class Sm90SplitKvPrefillKernel:
    """384-thread Hopper SM90a 2-Math-WG In-Register Block-Sparse Prefill kernel.

    - Producer WG 0 (40 regs): Warp 0 & Warp 1 stream 2-stage TMA ``K[64, D]`` and ``V[D, 64]``.
    - Math WG 1 & WG 2 (232 regs): Process 2 GQA query heads in parallel sharing the SAME TMA
      ``K/V`` stream, with ``Q`` loaded ONCE before the loop and ``acc_o`` kept 100% in registers
      across the entire KV split (zero intermediate ``partial_O`` HBM read-modify-write!).
    - When ``direct_output=True`` (``num_splits == 1``), writes final BF16 ``out`` directly with
      zero ``partial_O`` memory overhead; otherwise writes private ``partial_O[split_id]`` for
      atomic-free Phase 2 LSE merge.
    """

    def __init__(
        self,
        *,
        head_dim: int,
        block_size: int,
        num_math_wgs: int,
        causal: bool,
        direct_output: bool,
    ):
        self.head_dim = head_dim
        self.block_size = block_size
        self.block_shift = block_size.bit_length() - 1
        self.num_math_wgs = num_math_wgs
        self.causal = causal
        self.direct_output = direct_output
        self.bm = _BM_Q
        self.bn = _BN_KV
        self.kv_stages = 2
        self.threads_per_cta = (1 + num_math_wgs) * THREADS_PER_WARP_GROUP
        self.math_signaling_threads = 4 * num_math_wgs
        self.shared_storage = None
        self.dynamic_smem_bytes = 0
        self.k_tma_bytes = 0
        self.v_tma_bytes = 0

    @cute.jit
    def __call__(
        self,
        q_in: cute.Tensor,  # [T_q, H_q, D] bf16
        k_in: cute.Tensor,  # [T_k, H_kv, D] bf16
        v_in: cute.Tensor,  # [T_k, H_kv, D] bf16
        q_tile_meta: cute.Tensor,  # [num_q_tiles, 5] i32
        edge_kv_meta: cute.Tensor,  # [num_edges, 3] i32
        edge_masks: cute.Tensor,  # [num_edges, 64] i32
        out_bf16: cute.Tensor,  # [T_q, H_q, D] bf16 (used when direct_output=True)
        lse_out: cute.Tensor,  # [T_q, H_q] f32
        partial_o: cute.Tensor,  # [S, H_q, T_q, D] f32 (used when direct_output=False)
        partial_lse: cute.Tensor,  # [S, H_q, T_q] f32
        num_q_tiles: cutlass.Int32,
        num_q_heads: cutlass.Int32,
        num_kv_heads: cutlass.Int32,
        gqa_group: cutlass.Int32,
        num_splits: cutlass.Int32,
        total_keys: cutlass.Int32,
        sm_scale_log2: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        bf16 = cutlass.BFloat16
        f32 = cutlass.Float32
        k_major = warpgroup.OperandMajorMode.K
        mn_major = warpgroup.OperandMajorMode.MN
        row_major = utils.LayoutEnum.ROW_MAJOR
        col_major = utils.LayoutEnum.COL_MAJOR

        k_gmem = cute.make_tensor(
            k_in.iterator,
            cute.make_layout((total_keys, self.head_dim, num_kv_heads), stride=(num_kv_heads * self.head_dim, 1, self.head_dim)),
        )
        v_gmem = cute.make_tensor(
            v_in.iterator,
            cute.make_layout((self.head_dim, total_keys, num_kv_heads), stride=(1, num_kv_heads * self.head_dim, self.head_dim)),
        )

        qk_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_major, k_major, f32, (1, 1, 1), (self.bm, self.bn), warpgroup.OperandSource.SMEM
        )
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_major, mn_major, f32, (1, 1, 1), (self.bm, self.head_dim), warpgroup.OperandSource.RMEM
        )

        q_smem_layout = sm90_utils.make_smem_layout_a(row_major, (self.bm, self.bn, self.head_dim), bf16, self.num_math_wgs)
        k_smem_layout = sm90_utils.make_smem_layout_b(row_major, (self.bm, self.bn, self.head_dim), bf16, self.kv_stages)
        v_smem_layout = sm90_utils.make_smem_layout_b(col_major, (self.bm, self.head_dim, self.bn), bf16, self.kv_stages)

        k_stage_layout = cute.slice_(k_smem_layout, (None, None, 0))
        v_stage_layout = cute.slice_(v_smem_layout, (None, None, 0))
        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_gmem, k_stage_layout, (self.bn, self.head_dim)
        )
        v_tma_atom, v_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), v_gmem, v_stage_layout, (self.head_dim, self.bn)
        )
        self.k_tma_bytes = cute.size_in_bytes(bf16, k_stage_layout)
        self.v_tma_bytes = cute.size_in_bytes(bf16, v_stage_layout)

        @cute.struct
        class SharedStorage:
            k_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * self.kv_stages]
            v_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * self.kv_stages]
            q: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(q_smem_layout)], SMEM_ALIGNMENT_BYTES]
            k: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_smem_layout)], SMEM_ALIGNMENT_BYTES]
            v: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(v_smem_layout)], SMEM_ALIGNMENT_BYTES]

        self.shared_storage = SharedStorage
        self.dynamic_smem_bytes = SharedStorage.size_in_bytes()
        assert self.dynamic_smem_bytes <= SM90_OPTIN_SMEM_LIMIT_BYTES

        head_groups = (num_q_heads + cutlass.Int32(self.num_math_wgs - 1)) // cutlass.Int32(self.num_math_wgs)
        self.kernel(
            q_in,
            q_tile_meta,
            edge_kv_meta,
            edge_masks,
            out_bf16,
            lse_out,
            partial_o,
            partial_lse,
            num_q_heads,
            gqa_group,
            num_splits,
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
            grid=(num_q_tiles, head_groups, num_splits),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=self.dynamic_smem_bytes,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        q_in: cute.Tensor,
        q_tile_meta: cute.Tensor,
        edge_kv_meta: cute.Tensor,
        edge_masks: cute.Tensor,
        out_bf16: cute.Tensor,
        lse_out: cute.Tensor,
        partial_o: cute.Tensor,
        partial_lse: cute.Tensor,
        num_q_heads: cutlass.Int32,
        gqa_group: cutlass.Int32,
        num_splits: cutlass.Int32,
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
        qt_idx, hg_idx, split_id = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = cute.arch.make_warp_uniform(tidx // cutlass.Int32(THREADS_PER_WARP_GROUP))

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_q = storage.q.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
        s_k = storage.k.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        s_v = storage.v.get_tensor(v_smem_layout.outer, swizzle=v_smem_layout.inner)

        q_tok_start = q_tile_meta[qt_idx, cutlass.Int32(0)]
        q_tok_len = q_tile_meta[qt_idx, cutlass.Int32(1)]
        q_causal_start = q_tile_meta[qt_idx, cutlass.Int32(2)]
        qt_e_start = q_tile_meta[qt_idx, cutlass.Int32(3)]
        qt_e_end = q_tile_meta[qt_idx, cutlass.Int32(4)]

        # Partition this Q-tile's hitting KV edges across num_splits.
        total_e = qt_e_end - qt_e_start
        e_per_split = (total_e + num_splits - cutlass.Int32(1)) // num_splits
        e_start = qt_e_start + split_id * e_per_split
        e_end = e_start + e_per_split
        if e_end > qt_e_end:
            e_end = qt_e_end
        if e_start > qt_e_end:
            e_start = qt_e_end

        h_q_base = hg_idx * cutlass.Int32(self.num_math_wgs)
        # Note: num_math_wgs divides gqa_group (1 or 2), so all WGs in this CTA share the exact same h_kv!
        h_kv = h_q_base // gqa_group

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

        if cutlass.const_expr(self.num_math_wgs == 2):
            if wg_idx == cutlass.Int32(0):
                cute.arch.setmaxregister_decrease(40)
            else:
                cute.arch.setmaxregister_increase(232)

        if wg_idx == cutlass.Int32(0):
            if warp_idx == cutlass.Int32(0):
                ek = e_start
                while ek < e_end:
                    k_tok_s = edge_kv_meta[ek, cutlass.Int32(0)]
                    k_off = cute.domain_offset((k_tok_s, cutlass.Int32(0)), k_head_tma)
                    tiled_k = cute.local_tile(k_off, (self.bn, self.head_dim), (None, None))
                    k_smem_p, k_gmem_p = cpasync.tma_partition(
                        k_tma_atom, 0, cute.make_layout(1), cute.group_modes(s_k, 0, 2), cute.group_modes(tiled_k, 0, 2)
                    )
                    kh = k_producer.acquire_and_advance()
                    cute.copy(k_tma_atom, k_gmem_p[(None, 0, 0)], k_smem_p[(None, kh.index)], tma_bar_ptr=kh.barrier)
                    kh.commit()
                    ek = ek + cutlass.Int32(1)
            elif warp_idx == cutlass.Int32(1):
                ev = e_start
                while ev < e_end:
                    k_tok_s = edge_kv_meta[ev, cutlass.Int32(0)]
                    v_off = cute.domain_offset((cutlass.Int32(0), k_tok_s), v_head_tma)
                    tiled_v = cute.local_tile(v_off, (self.head_dim, self.bn), (None, None))
                    v_smem_p, v_gmem_p = cpasync.tma_partition(
                        v_tma_atom, 0, cute.make_layout(1), cute.group_modes(s_v, 0, 2), cute.group_modes(tiled_v, 0, 2)
                    )
                    vh = v_producer.acquire_and_advance()
                    cute.copy(v_tma_atom, v_gmem_p[(None, 0, 0)], v_smem_p[(None, vh.index)], tma_bar_ptr=vh.barrier)
                    vh.commit()
                    ev = ev + cutlass.Int32(1)
        else:
            math_wg = wg_idx - cutlass.Int32(1)
            wg_tidx = tidx - wg_idx * cutlass.Int32(THREADS_PER_WARP_GROUP)
            wg_warp = wg_tidx >> cutlass.Int32(5)
            lane = wg_tidx & cutlass.Int32(31)
            group_id = lane >> cutlass.Int32(2)
            tid_in_grp = lane & cutlass.Int32(3)
            m0 = wg_warp * cutlass.Int32(16) + group_id
            m1 = m0 + cutlass.Int32(8)
            h_q = h_q_base + math_wg
            wg_bar = pipeline.NamedBarrier(barrier_id=cutlass.Int32(1) + math_wg, num_threads=THREADS_PER_WARP_GROUP)

            # Load Q[64, D] ONCE into resident SMEM (100% coalesced 16 threads/row)!
            s_q_wg = s_q[(None, None, math_wg)]
            zero_bf16 = cutlass.BFloat16(0.0)
            thr_row = wg_tidx >> cutlass.Int32(4)
            thr_d = wg_tidx & cutlass.Int32(15)
            elems_d = self.head_dim // 16
            for r_step in cutlass.range_constexpr(self.bm // 8):
                m_load = cutlass.Int32(r_step * 8) + thr_row
                q_row_g = q_tok_start + m_load
                if (m_load < q_tok_len) & (h_q < num_q_heads):
                    for di in cutlass.range_constexpr(elems_d):
                        d_i = cutlass.Int32(di * 16) + thr_d
                        s_q_wg[m_load, d_i] = q_in[q_row_g, h_q, d_i]
                else:
                    for di in cutlass.range_constexpr(elems_d):
                        d_i = cutlass.Int32(di * 16) + thr_d
                        s_q_wg[m_load, d_i] = zero_bf16
            cute.arch.fence_view_async_shared()
            wg_bar.sync()

            qk_thr = qk_mma.get_slice(wg_tidx)
            pv_thr = pv_mma.get_slice(wg_tidx)
            q_frag = qk_thr.make_fragment_A(qk_thr.partition_A(s_q_wg))
            k_frag_staged = qk_thr.make_fragment_B(qk_thr.partition_B(s_k))
            v_frag_staged = pv_thr.make_fragment_B(pv_thr.partition_B(s_v))
            acc_s = qk_thr.make_fragment_C(qk_thr.partition_shape_C((self.bm, self.bn)))
            acc_o = pv_thr.make_fragment_C(pv_thr.partition_shape_C((self.bm, self.head_dim)))

            neg_inf = cutlass.Float32(_NEG_INF)
            zero_f32 = cutlass.Float32(0.0)
            one_f32 = cutlass.Float32(1.0)
            for item in cutlass.range(cute.size(acc_o), unroll_full=True):
                acc_o[item] = zero_f32
            m_run0 = neg_inf
            m_run1 = neg_inf
            l_run0 = zero_f32
            l_run1 = zero_f32
            q_pos0 = q_causal_start + m0
            q_pos1 = q_causal_start + m1

            e = e_start
            while e < e_end:
                k_tok_len = edge_kv_meta[e, cutlass.Int32(1)]
                k_local_start = edge_kv_meta[e, cutlass.Int32(2)]
                mask_m0 = edge_masks[e, m0]
                mask_m1 = edge_masks[e, m1]

                kh = k_consumer.wait_and_advance()
                vh = v_consumer.wait_and_advance()
                k_frag = k_frag_staged[(None, None, None, kh.index)]
                v_frag = v_frag_staged[(None, None, None, vh.index)]

                # WGMMA 1: S = Q @ K^T [64, 64], release K immediately!
                warpgroup.fence()
                for k_blk in cutlass.range_constexpr(cute.size(q_frag, mode=[2])):
                    qk_mma.set(warpgroup.Field.ACCUMULATE, k_blk != 0)
                    cute.gemm(qk_mma, acc_s, q_frag[None, None, k_blk], k_frag[None, None, k_blk], acc_s)
                warpgroup.commit_group()
                warpgroup.wait_group(0)
                kh.release()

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
                m_new0 = _fmax_f32(m_run0, row_max0) if has0 else m_run0
                m_new1 = _fmax_f32(m_run1, row_max1) if has1 else m_run1
                alpha0 = (_exp2_f32(m_run0 - m_new0) if m_run0 > neg_inf else zero_f32) if has0 else one_f32
                alpha1 = (_exp2_f32(m_run1 - m_new1) if m_run1 > neg_inf else zero_f32) if has1 else one_f32

                for do in cutlass.range_constexpr(self.head_dim // 8):
                    for di in cutlass.range_constexpr(2):
                        acc_o[((di, 0, do), 0, 0)] = acc_o[((di, 0, do), 0, 0)] * alpha0
                        acc_o[((di, 1, do), 0, 0)] = acc_o[((di, 1, do), 0, 0)] * alpha1
                l_run0 = l_run0 * alpha0
                l_run1 = l_run1 * alpha1

                row_sum0 = zero_f32
                row_sum1 = zero_f32
                for no in cutlass.range_constexpr(self.bn // 8):
                    for ni in cutlass.range_constexpr(2):
                        s0 = acc_s[((ni, 0, no), 0, 0)]
                        s1 = acc_s[((ni, 1, no), 0, 0)]
                        p0 = _exp2_f32(s0 - m_new0) if (has0 & (s0 > neg_inf)) else zero_f32
                        p1 = _exp2_f32(s1 - m_new1) if (has1 & (s1 > neg_inf)) else zero_f32
                        acc_s[((ni, 0, no), 0, 0)] = p0
                        acc_s[((ni, 1, no), 0, 0)] = p1
                        row_sum0 = row_sum0 + p0
                        row_sum1 = row_sum1 + p1

                row_sum0 = row_sum0 + cute.arch.shuffle_sync_bfly(row_sum0, offset=1)
                row_sum0 = row_sum0 + cute.arch.shuffle_sync_bfly(row_sum0, offset=2)
                row_sum1 = row_sum1 + cute.arch.shuffle_sync_bfly(row_sum1, offset=1)
                row_sum1 = row_sum1 + cute.arch.shuffle_sync_bfly(row_sum1, offset=2)
                l_run0 = l_run0 + row_sum0
                l_run1 = l_run1 + row_sum1
                m_run0 = m_new0
                m_run1 = m_new1

                # WGMMA 2: acc_o += P_bf16 @ V (100% in registers!)
                p_frag = _make_p_operand(acc_s, pv_mma.tv_layout_A)
                warpgroup.fence()
                for k_blk in cutlass.range_constexpr(cute.size(p_frag, mode=[2])):
                    pv_mma.set(warpgroup.Field.ACCUMULATE, True)
                    cute.gemm(pv_mma, acc_o, p_frag[None, None, k_blk], v_frag[None, None, k_blk], acc_o)
                warpgroup.commit_group()
                warpgroup.wait_group(0)
                vh.release()

                e = e + cutlass.Int32(1)

            # Epilogue: write ONCE per CTA (either direct BF16 out or partial_O for Phase 2 merge)!
            if h_q < num_q_heads:
                if m0 < q_tok_len:
                    qg0 = q_tok_start + m0
                    if cutlass.const_expr(self.direct_output):
                        if l_run0 > zero_f32:
                            inv_l0 = one_f32 / l_run0
                            for do in cutlass.range_constexpr(self.head_dim // 8):
                                for di in cutlass.range_constexpr(2):
                                    d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                    out_bf16[qg0, h_q, d_col] = cutlass.BFloat16(acc_o[((di, 0, do), 0, 0)] * inv_l0)
                            if tid_in_grp == cutlass.Int32(0):
                                lse_out[qg0, h_q] = (m_run0 + _log2_f32(l_run0)) * cutlass.Float32(_LN2)
                        else:
                            for do in cutlass.range_constexpr(self.head_dim // 8):
                                for di in cutlass.range_constexpr(2):
                                    d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                    out_bf16[qg0, h_q, d_col] = zero_bf16
                            if tid_in_grp == cutlass.Int32(0):
                                lse_out[qg0, h_q] = neg_inf
                    else:
                        if l_run0 > zero_f32:
                            inv_l0 = one_f32 / l_run0
                            for do in cutlass.range_constexpr(self.head_dim // 8):
                                for di in cutlass.range_constexpr(2):
                                    d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                    partial_o[split_id, h_q, qg0, d_col] = acc_o[((di, 0, do), 0, 0)] * inv_l0
                            if tid_in_grp == cutlass.Int32(0):
                                partial_lse[split_id, h_q, qg0] = m_run0 + _log2_f32(l_run0)

                if m1 < q_tok_len:
                    qg1 = q_tok_start + m1
                    if cutlass.const_expr(self.direct_output):
                        if l_run1 > zero_f32:
                            inv_l1 = one_f32 / l_run1
                            for do in cutlass.range_constexpr(self.head_dim // 8):
                                for di in cutlass.range_constexpr(2):
                                    d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                    out_bf16[qg1, h_q, d_col] = cutlass.BFloat16(acc_o[((di, 1, do), 0, 0)] * inv_l1)
                            if tid_in_grp == cutlass.Int32(0):
                                lse_out[qg1, h_q] = (m_run1 + _log2_f32(l_run1)) * cutlass.Float32(_LN2)
                        else:
                            for do in cutlass.range_constexpr(self.head_dim // 8):
                                for di in cutlass.range_constexpr(2):
                                    d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                    out_bf16[qg1, h_q, d_col] = zero_bf16
                            if tid_in_grp == cutlass.Int32(0):
                                lse_out[qg1, h_q] = neg_inf
                    else:
                        if l_run1 > zero_f32:
                            inv_l1 = one_f32 / l_run1
                            for do in cutlass.range_constexpr(self.head_dim // 8):
                                for di in cutlass.range_constexpr(2):
                                    d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                    partial_o[split_id, h_q, qg1, d_col] = acc_o[((di, 1, do), 0, 0)] * inv_l1
                            if tid_in_grp == cutlass.Int32(0):
                                partial_lse[split_id, h_q, qg1] = m_run1 + _log2_f32(l_run1)


class Sm90KvOuterDecodeTmaKernel:
    """GQA-Head-Packed Hopper SM90a Decode kernel for ``block_size == 64`` (zero schedule build!).

    Packs all ``G = H_q // H_kv`` GQA query heads of ``q_row`` into rows ``0..G-1`` of ONE
    resident ``s_q[64, D]`` tile, streams selected 64-token KV blocks via 2-stage TMA
    ``PipelineTmaAsync``, keeps ``acc_o`` + ``m_run`` + ``l_run`` 100% in registers across
    the entire split loop (zero intermediate HBM traffic), and writes ``partial_O`` once.
    """

    def __init__(self, *, head_dim: int, gqa_group: int, causal: bool):
        self.head_dim = head_dim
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

    @cute.jit
    def __call__(
        self,
        q_in: cute.Tensor,  # [T_q, H_q, D] bf16
        k_in: cute.Tensor,  # [T_k, H_kv, D] bf16
        v_in: cute.Tensor,  # [T_k, H_kv, D] bf16
        block_ids: cute.Tensor,  # [T_q, top_k] i32
        decode_meta: cute.Tensor,  # [T_q, 3] i32: (k_seq_start, k_seq_len, q_causal_pos)
        partial_o: cute.Tensor,  # [S, H_q, T_q, D] f32
        partial_lse: cute.Tensor,  # [S, H_q, T_q] f32
        num_splits: cutlass.Int32,
        total_queries: cutlass.Int32,
        num_kv_heads: cutlass.Int32,
        total_keys: cutlass.Int32,
        top_k: cutlass.Int32,
        sm_scale_log2: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        bf16 = cutlass.BFloat16
        f32 = cutlass.Float32
        k_major = warpgroup.OperandMajorMode.K
        mn_major = warpgroup.OperandMajorMode.MN
        row_major = utils.LayoutEnum.ROW_MAJOR
        col_major = utils.LayoutEnum.COL_MAJOR

        k_gmem = cute.make_tensor(
            k_in.iterator,
            cute.make_layout((total_keys, self.head_dim, num_kv_heads), stride=(num_kv_heads * self.head_dim, 1, self.head_dim)),
        )
        v_gmem = cute.make_tensor(
            v_in.iterator,
            cute.make_layout((self.head_dim, total_keys, num_kv_heads), stride=(1, num_kv_heads * self.head_dim, self.head_dim)),
        )

        qk_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_major, k_major, f32, (1, 1, 1), (self.bm, self.bn), warpgroup.OperandSource.SMEM
        )
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_major, mn_major, f32, (1, 1, 1), (self.bm, self.head_dim), warpgroup.OperandSource.RMEM
        )

        q_smem_layout = sm90_utils.make_smem_layout_a(row_major, (self.bm, self.bn, self.head_dim), bf16, 1)
        k_smem_layout = sm90_utils.make_smem_layout_b(row_major, (self.bm, self.bn, self.head_dim), bf16, self.kv_stages)
        v_smem_layout = sm90_utils.make_smem_layout_b(col_major, (self.bm, self.head_dim, self.bn), bf16, self.kv_stages)

        k_stage_layout = cute.slice_(k_smem_layout, (None, None, 0))
        v_stage_layout = cute.slice_(v_smem_layout, (None, None, 0))
        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_gmem, k_stage_layout, (self.bn, self.head_dim)
        )
        v_tma_atom, v_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), v_gmem, v_stage_layout, (self.head_dim, self.bn)
        )
        self.k_tma_bytes = cute.size_in_bytes(bf16, k_stage_layout)
        self.v_tma_bytes = cute.size_in_bytes(bf16, v_stage_layout)

        @cute.struct
        class SharedStorage:
            k_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * self.kv_stages]
            v_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * self.kv_stages]
            q: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(q_smem_layout)], SMEM_ALIGNMENT_BYTES]
            k: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_smem_layout)], SMEM_ALIGNMENT_BYTES]
            v: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(v_smem_layout)], SMEM_ALIGNMENT_BYTES]

        self.shared_storage = SharedStorage
        self.dynamic_smem_bytes = SharedStorage.size_in_bytes()
        assert self.dynamic_smem_bytes <= SM90_OPTIN_SMEM_LIMIT_BYTES

        self.kernel(
            q_in,
            block_ids,
            decode_meta,
            partial_o,
            partial_lse,
            num_splits,
            top_k,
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
            grid=(num_splits, total_queries, num_kv_heads),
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
        block_ids: cute.Tensor,
        decode_meta: cute.Tensor,
        partial_o: cute.Tensor,
        partial_lse: cute.Tensor,
        num_splits: cutlass.Int32,
        top_k: cutlass.Int32,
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
        split_id, q_row, h_kv = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = cute.arch.make_warp_uniform(tidx // cutlass.Int32(THREADS_PER_WARP_GROUP))

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_q = storage.q.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
        s_k = storage.k.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        s_v = storage.v.get_tensor(v_smem_layout.outer, swizzle=v_smem_layout.inner)
        s_q_2d = s_q[(None, None, 0)]

        k_seq_start = decode_meta[q_row, cutlass.Int32(0)]
        k_seq_len = decode_meta[q_row, cutlass.Int32(1)]
        q_causal_pos = decode_meta[q_row, cutlass.Int32(2)]

        # Disjoint slot partition of [0, top_k) owned exclusively by split_id.
        slots_per_split = (top_k + num_splits - cutlass.Int32(1)) // num_splits
        slot_start = split_id * slots_per_split
        slot_end = slot_start + slots_per_split
        if slot_end > top_k:
            slot_end = top_k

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
            if warp_idx == cutlass.Int32(0):
                s_i = slot_start
                while s_i < slot_end:
                    bid = block_ids[q_row, s_i]
                    if bid >= cutlass.Int32(0):
                        k_loc = bid * cutlass.Int32(self.bn)
                        if k_loc < k_seq_len:
                            k_off = cute.domain_offset((k_seq_start + k_loc, cutlass.Int32(0)), k_head_tma)
                            tiled_k = cute.local_tile(k_off, (self.bn, self.head_dim), (None, None))
                            k_smem_p, k_gmem_p = cpasync.tma_partition(
                                k_tma_atom, 0, cute.make_layout(1), cute.group_modes(s_k, 0, 2), cute.group_modes(tiled_k, 0, 2)
                            )
                            kh = k_producer.acquire_and_advance()
                            cute.copy(k_tma_atom, k_gmem_p[(None, 0, 0)], k_smem_p[(None, kh.index)], tma_bar_ptr=kh.barrier)
                            kh.commit()
                    s_i = s_i + cutlass.Int32(1)
            elif warp_idx == cutlass.Int32(1):
                s_i = slot_start
                while s_i < slot_end:
                    bid = block_ids[q_row, s_i]
                    if bid >= cutlass.Int32(0):
                        k_loc = bid * cutlass.Int32(self.bn)
                        if k_loc < k_seq_len:
                            v_off = cute.domain_offset((cutlass.Int32(0), k_seq_start + k_loc), v_head_tma)
                            tiled_v = cute.local_tile(v_off, (self.head_dim, self.bn), (None, None))
                            v_smem_p, v_gmem_p = cpasync.tma_partition(
                                v_tma_atom, 0, cute.make_layout(1), cute.group_modes(s_v, 0, 2), cute.group_modes(tiled_v, 0, 2)
                            )
                            vh = v_producer.acquire_and_advance()
                            cute.copy(v_tma_atom, v_gmem_p[(None, 0, 0)], v_smem_p[(None, vh.index)], tma_bar_ptr=vh.barrier)
                            vh.commit()
                    s_i = s_i + cutlass.Int32(1)
        else:
            wg_tidx = tidx - cutlass.Int32(THREADS_PER_WARP_GROUP)
            wg_warp = wg_tidx >> cutlass.Int32(5)
            lane = wg_tidx & cutlass.Int32(31)
            group_id = lane >> cutlass.Int32(2)
            tid_in_grp = lane & cutlass.Int32(3)
            m0 = wg_warp * cutlass.Int32(16) + group_id
            m1 = m0 + cutlass.Int32(8)
            wg_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=THREADS_PER_WARP_GROUP)

            # Pack ALL G GQA query heads of q_row into s_q_2d[0..G-1, D] ONCE before KV loop!
            h_q_base = h_kv * cutlass.Int32(self.gqa_group)
            zero_bf16 = cutlass.BFloat16(0.0)
            thr_row = wg_tidx >> cutlass.Int32(4)
            thr_d = wg_tidx & cutlass.Int32(15)
            elems_d = self.head_dim // 16
            for r_step in cutlass.range_constexpr(self.bm // 8):
                g_row = cutlass.Int32(r_step * 8) + thr_row
                if g_row < cutlass.Int32(self.gqa_group):
                    hq_g = h_q_base + g_row
                    for di in cutlass.range_constexpr(elems_d):
                        d_i = cutlass.Int32(di * 16) + thr_d
                        s_q_2d[g_row, d_i] = q_in[q_row, hq_g, d_i]
                else:
                    for di in cutlass.range_constexpr(elems_d):
                        d_i = cutlass.Int32(di * 16) + thr_d
                        s_q_2d[g_row, d_i] = zero_bf16
            cute.arch.fence_view_async_shared()
            wg_bar.sync()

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
            for item in cutlass.range_constexpr(cute.size(acc_o)):
                acc_o[item] = zero_f32
            m_run0 = neg_inf
            m_run1 = neg_inf
            l_run0 = zero_f32
            l_run1 = zero_f32

            s_i = slot_start
            while s_i < slot_end:
                bid = block_ids[q_row, s_i]
                if bid >= cutlass.Int32(0):
                    k_loc = bid * cutlass.Int32(self.bn)
                    if k_loc < k_seq_len:
                        kh = k_consumer.wait_and_advance()
                        vh = v_consumer.wait_and_advance()
                        k_frag = k_frag_staged[(None, None, None, kh.index)]
                        v_frag = v_frag_staged[(None, None, None, vh.index)]

                        # WGMMA 1: ALL G GQA heads x 64 KV tokens in ONE WGMMA!
                        warpgroup.fence()
                        for k_blk in cutlass.range_constexpr(cute.size(q_frag, mode=[2])):
                            qk_mma.set(warpgroup.Field.ACCUMULATE, k_blk != 0)
                            cute.gemm(qk_mma, acc_s, q_frag[None, None, k_blk], k_frag[None, None, k_blk], acc_s)
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)
                        kh.release()

                        row_max0 = neg_inf
                        row_max1 = neg_inf
                        for no in cutlass.range_constexpr(self.bn // 8):
                            for ni in cutlass.range_constexpr(2):
                                n_col = cutlass.Int32(no * 8 + ni) + tid_in_grp * cutlass.Int32(2)
                                k_pos = k_loc + n_col
                                tok_ok = k_pos < k_seq_len
                                if cutlass.const_expr(self.causal):
                                    tok_ok = tok_ok & (k_pos <= q_causal_pos)
                                ok0 = tok_ok & (m0 < cutlass.Int32(self.gqa_group))
                                ok1 = tok_ok & (m1 < cutlass.Int32(self.gqa_group))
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
                        m_new0 = _fmax_f32(m_run0, row_max0) if has0 else m_run0
                        m_new1 = _fmax_f32(m_run1, row_max1) if has1 else m_run1
                        alpha0 = (_exp2_f32(m_run0 - m_new0) if m_run0 > neg_inf else zero_f32) if has0 else one_f32
                        alpha1 = (_exp2_f32(m_run1 - m_new1) if m_run1 > neg_inf else zero_f32) if has1 else one_f32

                        # Rescale in-register acc_o BEFORE accumulating P @ V!
                        for do in cutlass.range_constexpr(self.head_dim // 8):
                            for di in cutlass.range_constexpr(2):
                                acc_o[((di, 0, do), 0, 0)] = acc_o[((di, 0, do), 0, 0)] * alpha0
                                acc_o[((di, 1, do), 0, 0)] = acc_o[((di, 1, do), 0, 0)] * alpha1
                        l_run0 = l_run0 * alpha0
                        l_run1 = l_run1 * alpha1

                        row_sum0 = zero_f32
                        row_sum1 = zero_f32
                        for no in cutlass.range_constexpr(self.bn // 8):
                            for ni in cutlass.range_constexpr(2):
                                s0 = acc_s[((ni, 0, no), 0, 0)]
                                s1 = acc_s[((ni, 1, no), 0, 0)]
                                p0 = _exp2_f32(s0 - m_new0) if (has0 & (s0 > neg_inf)) else zero_f32
                                p1 = _exp2_f32(s1 - m_new1) if (has1 & (s1 > neg_inf)) else zero_f32
                                acc_s[((ni, 0, no), 0, 0)] = p0
                                acc_s[((ni, 1, no), 0, 0)] = p1
                                row_sum0 = row_sum0 + p0
                                row_sum1 = row_sum1 + p1

                        row_sum0 = row_sum0 + cute.arch.shuffle_sync_bfly(row_sum0, offset=1)
                        row_sum0 = row_sum0 + cute.arch.shuffle_sync_bfly(row_sum0, offset=2)
                        row_sum1 = row_sum1 + cute.arch.shuffle_sync_bfly(row_sum1, offset=1)
                        row_sum1 = row_sum1 + cute.arch.shuffle_sync_bfly(row_sum1, offset=2)
                        l_run0 = l_run0 + row_sum0
                        l_run1 = l_run1 + row_sum1
                        m_run0 = m_new0
                        m_run1 = m_new1

                        # WGMMA 2: accumulate P_bf16 @ V directly into rescaled acc_o!
                        p_frag = _make_p_operand(acc_s, pv_mma.tv_layout_A)
                        warpgroup.fence()
                        for k_blk in cutlass.range_constexpr(cute.size(p_frag, mode=[2])):
                            pv_mma.set(warpgroup.Field.ACCUMULATE, True)
                            cute.gemm(pv_mma, acc_o, p_frag[None, None, k_blk], v_frag[None, None, k_blk], acc_o)
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)
                        vh.release()
                s_i = s_i + cutlass.Int32(1)

            # Epilogue: write normalized partial_O and partial_LSE ONCE per CTA!
            if (m0 < cutlass.Int32(self.gqa_group)) & (l_run0 > zero_f32):
                hq0 = h_q_base + m0
                inv_l0 = one_f32 / l_run0
                for do in cutlass.range_constexpr(self.head_dim // 8):
                    for di in cutlass.range_constexpr(2):
                        d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                        partial_o[split_id, hq0, q_row, d_col] = acc_o[((di, 0, do), 0, 0)] * inv_l0
                if tid_in_grp == cutlass.Int32(0):
                    partial_lse[split_id, hq0, q_row] = m_run0 + _log2_f32(l_run0)

            if (m1 < cutlass.Int32(self.gqa_group)) & (l_run1 > zero_f32):
                hq1 = h_q_base + m1
                inv_l1 = one_f32 / l_run1
                for do in cutlass.range_constexpr(self.head_dim // 8):
                    for di in cutlass.range_constexpr(2):
                        d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                        partial_o[split_id, hq1, q_row, d_col] = acc_o[((di, 1, do), 0, 0)] * inv_l1
                if tid_in_grp == cutlass.Int32(0):
                    partial_lse[split_id, hq1, q_row] = m_run1 + _log2_f32(l_run1)


class Sm90KvOuterDecodeGatherKernel:
    """GQA-Head-Packed Hopper SM90a Decode kernel for ``block_size in {4, 8, 16, 32}`` (zero schedule!).

    Packs ``PACK_B = 64 // block_size`` selected block IDs per 64-token SMEM tile via
    100%-coalesced 16-thread-per-row gather directly into swizzled ``s_k[64, D]`` and ``s_v[D, 64]``,
    then executes the exact same GQA-packed in-register FlashAttention WGMMA loop!
    """

    def __init__(self, *, head_dim: int, block_size: int, gqa_group: int, causal: bool):
        self.head_dim = head_dim
        self.block_size = block_size
        self.block_shift = block_size.bit_length() - 1
        self.pack_b = _BN_KV // block_size
        self.gqa_group = gqa_group
        self.causal = causal
        self.bm = _BM_Q
        self.bn = _BN_KV
        self.threads_per_cta = THREADS_PER_WARP_GROUP
        self.shared_storage = None
        self.dynamic_smem_bytes = 0

    @cute.jit
    def __call__(
        self,
        q_in: cute.Tensor,
        k_in: cute.Tensor,
        v_in: cute.Tensor,
        block_ids: cute.Tensor,
        decode_meta: cute.Tensor,
        partial_o: cute.Tensor,
        partial_lse: cute.Tensor,
        num_splits: cutlass.Int32,
        total_queries: cutlass.Int32,
        num_kv_heads: cutlass.Int32,
        top_k: cutlass.Int32,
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

        qk_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_major, k_major, f32, (1, 1, 1), (self.bm, self.bn), warpgroup.OperandSource.SMEM
        )
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_major, mn_major, f32, (1, 1, 1), (self.bm, self.head_dim), warpgroup.OperandSource.RMEM
        )

        q_smem_layout = sm90_utils.make_smem_layout_a(row_major, (self.bm, self.bn, self.head_dim), bf16, 1)
        k_smem_layout = sm90_utils.make_smem_layout_b(row_major, (self.bm, self.bn, self.head_dim), bf16, 1)
        v_smem_layout = sm90_utils.make_smem_layout_b(col_major, (self.bm, self.head_dim, self.bn), bf16, 1)

        @cute.struct
        class SharedStorage:
            tok_valid: cute.struct.Align[cute.struct.MemRange[i32, self.bn], 16]
            q: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(q_smem_layout)], SMEM_ALIGNMENT_BYTES]
            k: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_smem_layout)], SMEM_ALIGNMENT_BYTES]
            v: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(v_smem_layout)], SMEM_ALIGNMENT_BYTES]

        self.shared_storage = SharedStorage
        self.dynamic_smem_bytes = SharedStorage.size_in_bytes()
        assert self.dynamic_smem_bytes <= SM90_OPTIN_SMEM_LIMIT_BYTES

        self.kernel(
            q_in,
            k_in,
            v_in,
            block_ids,
            decode_meta,
            partial_o,
            partial_lse,
            num_splits,
            top_k,
            sm_scale_log2,
            qk_mma,
            pv_mma,
            q_smem_layout,
            k_smem_layout,
            v_smem_layout,
        ).launch(
            grid=(num_splits, total_queries, num_kv_heads),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=self.dynamic_smem_bytes,
            stream=stream,
            min_blocks_per_mp=3,
        )

    @cute.kernel
    def kernel(
        self,
        q_in: cute.Tensor,
        k_in: cute.Tensor,
        v_in: cute.Tensor,
        block_ids: cute.Tensor,
        decode_meta: cute.Tensor,
        partial_o: cute.Tensor,
        partial_lse: cute.Tensor,
        num_splits: cutlass.Int32,
        top_k: cutlass.Int32,
        sm_scale_log2: cutlass.Float32,
        qk_mma: cute.TiledMma,
        pv_mma: cute.TiledMma,
        q_smem_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
        v_smem_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        split_id, q_row, h_kv = cute.arch.block_idx()
        wg_warp = tidx >> cutlass.Int32(5)
        lane = tidx & cutlass.Int32(31)
        group_id = lane >> cutlass.Int32(2)
        tid_in_grp = lane & cutlass.Int32(3)
        m0 = wg_warp * cutlass.Int32(16) + group_id
        m1 = m0 + cutlass.Int32(8)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_tok_valid = storage.tok_valid.get_tensor(cute.make_layout((self.bn,)))
        s_q = storage.q.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
        s_k = storage.k.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        s_v = storage.v.get_tensor(v_smem_layout.outer, swizzle=v_smem_layout.inner)
        s_q_2d = s_q[(None, None, 0)]
        s_k_2d = s_k[(None, None, 0)]
        s_v_2d = s_v[(None, None, 0)]

        k_seq_start = decode_meta[q_row, cutlass.Int32(0)]
        k_seq_len = decode_meta[q_row, cutlass.Int32(1)]
        q_causal_pos = decode_meta[q_row, cutlass.Int32(2)]

        # Pack ALL G GQA query heads of q_row into s_q_2d[0..G-1, D] ONCE.
        h_q_base = h_kv * cutlass.Int32(self.gqa_group)
        zero_bf16 = cutlass.BFloat16(0.0)
        thr_row = tidx >> cutlass.Int32(4)  # 0..7
        thr_d = tidx & cutlass.Int32(15)  # 0..15
        elems_d = self.head_dim // 16
        for r_step in cutlass.range_constexpr(self.bm // 8):
            g_row = cutlass.Int32(r_step * 8) + thr_row
            if g_row < cutlass.Int32(self.gqa_group):
                hq_g = h_q_base + g_row
                for di in cutlass.range_constexpr(elems_d):
                    d_i = cutlass.Int32(di * 16) + thr_d
                    s_q_2d[g_row, d_i] = q_in[q_row, hq_g, d_i]
            else:
                for di in cutlass.range_constexpr(elems_d):
                    d_i = cutlass.Int32(di * 16) + thr_d
                    s_q_2d[g_row, d_i] = zero_bf16
        cute.arch.fence_view_async_shared()
        cute.arch.sync_threads()

        qk_thr = qk_mma.get_slice(tidx)
        pv_thr = pv_mma.get_slice(tidx)
        q_frag = qk_thr.make_fragment_A(qk_thr.partition_A(s_q_2d))
        k_frag = qk_thr.make_fragment_B(qk_thr.partition_B(s_k_2d))
        v_frag = pv_thr.make_fragment_B(pv_thr.partition_B(s_v_2d))
        acc_s = qk_thr.make_fragment_C(qk_thr.partition_shape_C((self.bm, self.bn)))
        acc_o = pv_thr.make_fragment_C(pv_thr.partition_shape_C((self.bm, self.head_dim)))

        neg_inf = cutlass.Float32(_NEG_INF)
        zero_f32 = cutlass.Float32(0.0)
        one_f32 = cutlass.Float32(1.0)
        for item in cutlass.range_constexpr(cute.size(acc_o)):
            acc_o[item] = zero_f32
        m_run0 = neg_inf
        m_run1 = neg_inf
        l_run0 = zero_f32
        l_run1 = zero_f32

        # Disjoint slot range partitioned across num_splits in chunks of PACK_B blocks.
        slots_per_split = (top_k + num_splits - cutlass.Int32(1)) // num_splits
        slot_start = split_id * slots_per_split
        slot_end = slot_start + slots_per_split
        if slot_end > top_k:
            slot_end = top_k

        s_base = slot_start
        while s_base < slot_end:
            # Coalesced gather of up to PACK_B selected blocks (= 64 KV tokens) into s_k_2d / s_v_2d!
            for r_step in cutlass.range_constexpr(self.bn // 8):
                n_row = cutlass.Int32(r_step * 8) + thr_row
                sub = n_row >> cutlass.Int32(self.block_shift)
                in_blk = n_row & cutlass.Int32(self.block_size - 1)
                slot_idx = s_base + sub
                tok_ok = cutlass.Int32(0)
                k_glob_row = cutlass.Int32(0)
                if slot_idx < slot_end:
                    bid = block_ids[q_row, slot_idx]
                    if bid >= cutlass.Int32(0):
                        k_loc_pos = bid * cutlass.Int32(self.block_size) + in_blk
                        if k_loc_pos < k_seq_len:
                            if cutlass.const_expr(self.causal):
                                if k_loc_pos <= q_causal_pos:
                                    tok_ok = cutlass.Int32(1)
                                    k_glob_row = k_seq_start + k_loc_pos
                            else:
                                tok_ok = cutlass.Int32(1)
                                k_glob_row = k_seq_start + k_loc_pos
                if thr_d == cutlass.Int32(0):
                    s_tok_valid[n_row] = tok_ok
                if tok_ok != cutlass.Int32(0):
                    for di in cutlass.range_constexpr(elems_d):
                        d_i = cutlass.Int32(di * 16) + thr_d
                        s_k_2d[n_row, d_i] = k_in[k_glob_row, h_kv, d_i]
                        s_v_2d[d_i, n_row] = v_in[k_glob_row, h_kv, d_i]
                else:
                    for di in cutlass.range_constexpr(elems_d):
                        d_i = cutlass.Int32(di * 16) + thr_d
                        s_k_2d[n_row, d_i] = zero_bf16
                        s_v_2d[d_i, n_row] = zero_bf16

            cute.arch.fence_view_async_shared()
            cute.arch.sync_threads()

            # WGMMA 1: ALL G GQA heads x 64 packed KV tokens in ONE WGMMA!
            warpgroup.fence()
            for k_blk in cutlass.range_constexpr(cute.size(q_frag, mode=[2])):
                qk_mma.set(warpgroup.Field.ACCUMULATE, k_blk != 0)
                cute.gemm(qk_mma, acc_s, q_frag[None, None, k_blk], k_frag[None, None, k_blk], acc_s)
            warpgroup.commit_group()
            warpgroup.wait_group(0)

            row_max0 = neg_inf
            row_max1 = neg_inf
            for no in cutlass.range_constexpr(self.bn // 8):
                for ni in cutlass.range_constexpr(2):
                    n_col = cutlass.Int32(no * 8 + ni) + tid_in_grp * cutlass.Int32(2)
                    tok_ok = s_tok_valid[n_col] != cutlass.Int32(0)
                    ok0 = tok_ok & (m0 < cutlass.Int32(self.gqa_group))
                    ok1 = tok_ok & (m1 < cutlass.Int32(self.gqa_group))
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
            m_new0 = _fmax_f32(m_run0, row_max0) if has0 else m_run0
            m_new1 = _fmax_f32(m_run1, row_max1) if has1 else m_run1
            alpha0 = (_exp2_f32(m_run0 - m_new0) if m_run0 > neg_inf else zero_f32) if has0 else one_f32
            alpha1 = (_exp2_f32(m_run1 - m_new1) if m_run1 > neg_inf else zero_f32) if has1 else one_f32

            for do in cutlass.range_constexpr(self.head_dim // 8):
                for di in cutlass.range_constexpr(2):
                    acc_o[((di, 0, do), 0, 0)] = acc_o[((di, 0, do), 0, 0)] * alpha0
                    acc_o[((di, 1, do), 0, 0)] = acc_o[((di, 1, do), 0, 0)] * alpha1
            l_run0 = l_run0 * alpha0
            l_run1 = l_run1 * alpha1

            row_sum0 = zero_f32
            row_sum1 = zero_f32
            for no in cutlass.range_constexpr(self.bn // 8):
                for ni in cutlass.range_constexpr(2):
                    s0 = acc_s[((ni, 0, no), 0, 0)]
                    s1 = acc_s[((ni, 1, no), 0, 0)]
                    p0 = _exp2_f32(s0 - m_new0) if (has0 & (s0 > neg_inf)) else zero_f32
                    p1 = _exp2_f32(s1 - m_new1) if (has1 & (s1 > neg_inf)) else zero_f32
                    acc_s[((ni, 0, no), 0, 0)] = p0
                    acc_s[((ni, 1, no), 0, 0)] = p1
                    row_sum0 = row_sum0 + p0
                    row_sum1 = row_sum1 + p1

            row_sum0 = row_sum0 + cute.arch.shuffle_sync_bfly(row_sum0, offset=1)
            row_sum0 = row_sum0 + cute.arch.shuffle_sync_bfly(row_sum0, offset=2)
            row_sum1 = row_sum1 + cute.arch.shuffle_sync_bfly(row_sum1, offset=1)
            row_sum1 = row_sum1 + cute.arch.shuffle_sync_bfly(row_sum1, offset=2)
            l_run0 = l_run0 + row_sum0
            l_run1 = l_run1 + row_sum1
            m_run0 = m_new0
            m_run1 = m_new1

            p_frag = _make_p_operand(acc_s, pv_mma.tv_layout_A)
            warpgroup.fence()
            for k_blk in cutlass.range_constexpr(cute.size(p_frag, mode=[2])):
                pv_mma.set(warpgroup.Field.ACCUMULATE, True)
                cute.gemm(pv_mma, acc_o, p_frag[None, None, k_blk], v_frag[None, None, k_blk], acc_o)
            warpgroup.commit_group()
            warpgroup.wait_group(0)
            cute.arch.sync_threads()

            s_base = s_base + cutlass.Int32(self.pack_b)

        # Epilogue: write normalized partial_O and partial_LSE ONCE per CTA!
        if (m0 < cutlass.Int32(self.gqa_group)) & (l_run0 > zero_f32):
            hq0 = h_q_base + m0
            inv_l0 = one_f32 / l_run0
            for do in cutlass.range_constexpr(self.head_dim // 8):
                for di in cutlass.range_constexpr(2):
                    d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                    partial_o[split_id, hq0, q_row, d_col] = acc_o[((di, 0, do), 0, 0)] * inv_l0
            if tid_in_grp == cutlass.Int32(0):
                partial_lse[split_id, hq0, q_row] = m_run0 + _log2_f32(l_run0)

        if (m1 < cutlass.Int32(self.gqa_group)) & (l_run1 > zero_f32):
            hq1 = h_q_base + m1
            inv_l1 = one_f32 / l_run1
            for do in cutlass.range_constexpr(self.head_dim // 8):
                for di in cutlass.range_constexpr(2):
                    d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                    partial_o[split_id, hq1, q_row, d_col] = acc_o[((di, 1, do), 0, 0)] * inv_l1
            if tid_in_grp == cutlass.Int32(0):
                partial_lse[split_id, hq1, q_row] = m_run1 + _log2_f32(l_run1)


class Sm90KvOuterPhase1Kernel:
    """Hopper SM90a pure-Python CuTeDSL KV-Outer Prefill Phase 1 kernel (3-warp TMA K/V/Q + coalesced partial_o)."""

    def __init__(
        self,
        *,
        head_dim: int,
        block_size: int,
        gqa_group: int,
        gqa_per_cta: int,
        causal: bool,
    ):
        self.head_dim = head_dim
        self.block_size = block_size
        self.block_shift = block_size.bit_length() - 1
        self.gqa_group = gqa_group
        self.gqa_per_cta = gqa_per_cta
        self.gqa_blocks = gqa_group // gqa_per_cta
        self.causal = causal
        self.bm = _BM_Q
        self.bn = _BN_KV
        self.kv_stages = 2
        self.q_stages = 2
        self.threads_per_cta = 2 * THREADS_PER_WARP_GROUP
        self.math_signaling_threads = 4
        self.shared_storage = None
        self.dynamic_smem_bytes = 0
        self.q_tma_bytes = 0
        self.k_tma_bytes = 0
        self.v_tma_bytes = 0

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
        partial_o: cute.Tensor,  # [S, H_q, T_q, D] f32
        partial_lse: cute.Tensor,  # [S, H_q, T_q] f32
        num_splits: cutlass.Int32,
        total_queries: cutlass.Int32,
        num_q_heads: cutlass.Int32,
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

        q_gmem = cute.make_tensor(
            q_in.iterator,
            cute.make_layout((total_queries, self.head_dim, num_q_heads), stride=(num_q_heads * self.head_dim, 1, self.head_dim)),
        )
        k_gmem = cute.make_tensor(
            k_in.iterator,
            cute.make_layout((total_keys, self.head_dim, num_kv_heads), stride=(num_kv_heads * self.head_dim, 1, self.head_dim)),
        )
        v_gmem = cute.make_tensor(
            v_in.iterator,
            cute.make_layout((self.head_dim, total_keys, num_kv_heads), stride=(1, num_kv_heads * self.head_dim, self.head_dim)),
        )

        qk_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_major, k_major, f32, (1, 1, 1), (self.bm, self.bn), warpgroup.OperandSource.SMEM
        )
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_major, mn_major, f32, (1, 1, 1), (self.bm, self.head_dim), warpgroup.OperandSource.RMEM
        )

        q_smem_layout = sm90_utils.make_smem_layout_a(row_major, (self.bm, self.bn, self.head_dim), bf16, self.q_stages)
        k_smem_layout = sm90_utils.make_smem_layout_b(row_major, (self.bm, self.bn, self.head_dim), bf16, self.kv_stages)
        v_smem_layout = sm90_utils.make_smem_layout_b(col_major, (self.bm, self.head_dim, self.bn), bf16, self.kv_stages)

        q_stage_layout = cute.slice_(q_smem_layout, (None, None, 0))
        k_stage_layout = cute.slice_(k_smem_layout, (None, None, 0))
        v_stage_layout = cute.slice_(v_smem_layout, (None, None, 0))

        q_tma_atom, q_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), q_gmem, q_stage_layout, (self.bm, self.head_dim)
        )
        k_tma_atom, k_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), k_gmem, k_stage_layout, (self.bn, self.head_dim)
        )
        v_tma_atom, v_tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), v_gmem, v_stage_layout, (self.head_dim, self.bn)
        )
        self.q_tma_bytes = cute.size_in_bytes(bf16, q_stage_layout)
        self.k_tma_bytes = cute.size_in_bytes(bf16, k_stage_layout)
        self.v_tma_bytes = cute.size_in_bytes(bf16, v_stage_layout)

        @cute.struct
        class SharedStorage:
            q_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * self.q_stages]
            k_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * self.kv_stages]
            v_mbarriers: cute.struct.MemRange[cutlass.Int64, 2 * self.kv_stages]
            s_mask: cute.struct.Align[cute.struct.MemRange[i32, self.bm], 16]
            s_row_m: cute.struct.Align[cute.struct.MemRange[f32, self.bm], 16]
            s_row_l: cute.struct.Align[cute.struct.MemRange[f32, self.bm], 16]
            q: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(q_smem_layout)], SMEM_ALIGNMENT_BYTES]
            k: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_smem_layout)], SMEM_ALIGNMENT_BYTES]
            v: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(v_smem_layout)], SMEM_ALIGNMENT_BYTES]
            o_buf: cute.struct.Align[cute.struct.MemRange[f32, self.bm * self.head_dim], 128]

        self.shared_storage = SharedStorage
        self.dynamic_smem_bytes = SharedStorage.size_in_bytes()
        assert self.dynamic_smem_bytes <= SM90_OPTIN_SMEM_LIMIT_BYTES

        self.kernel(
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
            q_tma_atom,
            q_tma_tensor,
            k_tma_atom,
            k_tma_tensor,
            v_tma_atom,
            v_tma_tensor,
            q_smem_layout,
            k_smem_layout,
            v_smem_layout,
        ).launch(
            grid=(num_splits, num_kv_heads, self.gqa_blocks),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            smem=self.dynamic_smem_bytes,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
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
        q_tma_atom: cute.CopyAtom,
        q_tma_tensor: cute.Tensor,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        v_tma_atom: cute.CopyAtom,
        v_tma_tensor: cute.Tensor,
        q_smem_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
        v_smem_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        shard_id, h_kv, gqa_blk = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = cute.arch.make_warp_uniform(tidx // cutlass.Int32(THREADS_PER_WARP_GROUP))

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        s_mask = storage.s_mask.get_tensor(cute.make_layout((self.bm,)))
        s_row_m = storage.s_row_m.get_tensor(cute.make_layout((self.bm,)))
        s_row_l = storage.s_row_l.get_tensor(cute.make_layout((self.bm,)))
        s_q = storage.q.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
        s_k = storage.k.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
        s_v = storage.v.get_tensor(v_smem_layout.outer, swizzle=v_smem_layout.inner)
        s_o_buf = storage.o_buf.get_tensor(cute.make_layout((self.bm, self.head_dim), stride=(self.head_dim, 1)))

        kv_start = shard_kv_offsets[shard_id]
        kv_end = shard_kv_offsets[shard_id + cutlass.Int32(1)]
        h_q_blk_base = h_kv * cutlass.Int32(self.gqa_group) + gqa_blk * cutlass.Int32(self.gqa_per_cta)

        prod_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
        cons_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.math_signaling_threads)
        q_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.q_mbarriers.data_ptr(),
            num_stages=self.q_stages,
            producer_group=prod_group,
            consumer_group=cons_group,
            tx_count=self.q_tma_bytes,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
            tidx=tidx,
            defer_sync=True,
        )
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
        q_producer, q_consumer = q_pipeline.make_participants()
        k_producer, k_consumer = k_pipeline.make_participants()
        v_producer, v_consumer = v_pipeline.make_participants()

        k_head_tma = k_tma_tensor[(None, None, h_kv)]
        v_head_tma = v_tma_tensor[(None, None, h_kv)]

        if wg_idx == cutlass.Int32(0):
            # Producer Warpgroup: warp 0 streams K, warp 1 streams V, warp 2 prefetches Q via TMA!
            if warp_idx == cutlass.Int32(0):
                kvt_k = kv_start
                while kvt_k < kv_end:
                    k_tok_start = kv_tile_meta[kvt_k, cutlass.Int32(0)]
                    k_off = cute.domain_offset((k_tok_start, cutlass.Int32(0)), k_head_tma)
                    tiled_k = cute.local_tile(k_off, (self.bn, self.head_dim), (None, None))
                    k_smem_p, k_gmem_p = cpasync.tma_partition(
                        k_tma_atom, 0, cute.make_layout(1), cute.group_modes(s_k, 0, 2), cute.group_modes(tiled_k, 0, 2)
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
                        v_tma_atom, 0, cute.make_layout(1), cute.group_modes(s_v, 0, 2), cute.group_modes(tiled_v, 0, 2)
                    )
                    vh = v_producer.acquire_and_advance()
                    cute.copy(v_tma_atom, v_gmem_p[(None, 0, 0)], v_smem_p[(None, vh.index)], tma_bar_ptr=vh.barrier)
                    vh.commit()
                    kvt_v = kvt_v + cutlass.Int32(1)
            elif warp_idx == cutlass.Int32(2):
                kvt_q = kv_start
                while kvt_q < kv_end:
                    e_start = kv_tile_meta[kvt_q, cutlass.Int32(3)]
                    e_end = kv_tile_meta[kvt_q, cutlass.Int32(4)]
                    eq = e_start
                    while eq < e_end:
                        qt_i = edge_q_tile[eq]
                        q_tok_s = q_tile_meta[qt_i, cutlass.Int32(0)]
                        for g_idx in cutlass.range_constexpr(self.gqa_per_cta):
                            hq_i = h_q_blk_base + cutlass.Int32(g_idx)
                            q_head_tma = q_tma_tensor[(None, None, hq_i)]
                            q_off = cute.domain_offset((q_tok_s, cutlass.Int32(0)), q_head_tma)
                            tiled_q = cute.local_tile(q_off, (self.bm, self.head_dim), (None, None))
                            q_smem_p, q_gmem_p = cpasync.tma_partition(
                                q_tma_atom, 0, cute.make_layout(1), cute.group_modes(s_q, 0, 2), cute.group_modes(tiled_q, 0, 2)
                            )
                            qh = q_producer.acquire_and_advance()
                            cute.copy(q_tma_atom, q_gmem_p[(None, 0, 0)], q_smem_p[(None, qh.index)], tma_bar_ptr=qh.barrier)
                            qh.commit()
                        eq = eq + cutlass.Int32(1)
                    kvt_q = kvt_q + cutlass.Int32(1)
        else:
            # Math Warpgroup (128 threads): WGMMA 1/2 + SMEM-staged 100%-coalesced partial_o update!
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
            q_frag_staged = qk_thr.make_fragment_A(qk_thr.partition_A(s_q))
            k_frag_staged = qk_thr.make_fragment_B(qk_thr.partition_B(s_k))
            v_frag_staged = pv_thr.make_fragment_B(pv_thr.partition_B(s_v))
            acc_s = qk_thr.make_fragment_C(qk_thr.partition_shape_C((self.bm, self.bn)))
            acc_o = pv_thr.make_fragment_C(pv_thr.partition_shape_C((self.bm, self.head_dim)))

            neg_inf = cutlass.Float32(_NEG_INF)
            zero_f32 = cutlass.Float32(0.0)
            one_f32 = cutlass.Float32(1.0)
            elems_per_lane = self.head_dim // 32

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

                    for g_idx in cutlass.range_constexpr(self.gqa_per_cta):
                        h_q = h_q_blk_base + cutlass.Int32(g_idx)

                        # Wait for TMA-prefetched Q tile and run WGMMA 1, then release Q stage early!
                        qh = q_consumer.wait_and_advance()
                        q_frag = q_frag_staged[(None, None, None, qh.index)]
                        warpgroup.fence()
                        for k_blk in cutlass.range_constexpr(cute.size(q_frag, mode=[2])):
                            qk_mma.set(warpgroup.Field.ACCUMULATE, k_blk != 0)
                            cute.gemm(qk_mma, acc_s, q_frag[None, None, k_blk], k_frag[None, None, k_blk], acc_s)
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)
                        qh.release()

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

                        # WGMMA 2: acc_o = P_bf16 @ V [64, D]
                        p_frag = _make_p_operand(acc_s, pv_mma.tv_layout_A)
                        warpgroup.fence()
                        for k_blk in cutlass.range_constexpr(cute.size(p_frag, mode=[2])):
                            pv_mma.set(warpgroup.Field.ACCUMULATE, k_blk != 0)
                            cute.gemm(pv_mma, acc_o, p_frag[None, None, k_blk], v_frag[None, None, k_blk], acc_o)
                        warpgroup.commit_group()
                        warpgroup.wait_group(0)

                        # Stage acc_o + row stats into SMEM so all 32 warp lanes do 100%-coalesced 128B RMW!
                        for do in cutlass.range_constexpr(self.head_dim // 8):
                            for di in cutlass.range_constexpr(2):
                                d_col = cutlass.Int32(do * 8 + di) + tid_in_grp * cutlass.Int32(2)
                                s_o_buf[m0, d_col] = acc_o[((di, 0, do), 0, 0)]
                                s_o_buf[m1, d_col] = acc_o[((di, 1, do), 0, 0)]
                        if tid_in_grp == cutlass.Int32(0):
                            s_row_m[m0] = row_max0
                            s_row_l[m0] = row_sum0
                            s_row_m[m1] = row_max1
                            s_row_l[m1] = row_sum1
                        wg_bar.sync()

                        # Warp-wide 100% coalesced partial_o merge: 32 consecutive lanes per row, 4 warps x 16 steps.
                        for r_step in cutlass.range_constexpr(self.bm // 4):
                            row = cutlass.Int32(r_step * 4) + wg_warp
                            if row < q_tok_len:
                                r_sum = s_row_l[row]
                                if r_sum > zero_f32:
                                    r_max = s_row_m[row]
                                    qg = q_tok_start + row
                                    lse_prev = partial_lse[shard_id, h_q, qg]
                                    lse_tile = r_max + _log2_f32(r_sum)
                                    if lse_prev == neg_inf:
                                        inv_l = one_f32 / r_sum
                                        for r in cutlass.range_constexpr(elems_per_lane):
                                            d = lane + cutlass.Int32(r * 32)
                                            partial_o[shard_id, h_q, qg, d] = s_o_buf[row, d] * inv_l
                                        if lane == cutlass.Int32(0):
                                            partial_lse[shard_id, h_q, qg] = lse_tile
                                    else:
                                        lse_hi = _fmax_f32(lse_prev, lse_tile)
                                        lse_lo = lse_prev + lse_tile - lse_hi
                                        lse_new = lse_hi + _log2_f32(one_f32 + _exp2_f32(lse_lo - lse_hi))
                                        alpha = _exp2_f32(lse_prev - lse_new)
                                        beta = _exp2_f32(r_max - lse_new)
                                        for r in cutlass.range_constexpr(elems_per_lane):
                                            d = lane + cutlass.Int32(r * 32)
                                            prev_v = partial_o[shard_id, h_q, qg, d]
                                            partial_o[shard_id, h_q, qg, d] = alpha * prev_v + beta * s_o_buf[row, d]
                                        if lane == cutlass.Int32(0):
                                            partial_lse[shard_id, h_q, qg] = lse_new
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
        partial_o: cute.Tensor,  # [S, H_q, T_q, D] f32
        partial_lse: cute.Tensor,  # [S, H_q, T_q] f32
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
                denom = zero_f32
                s = cutlass.Int32(0)
                while s < num_splits:
                    v_lse = partial_lse[s, h_q, q_idx]
                    if v_lse > neg_inf:
                        denom = denom + _exp2_f32(v_lse - max_lse)
                    s = s + cutlass.Int32(1)
                lse_final = max_lse + _log2_f32(denom)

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


def _choose_gqa_per_cta(gqa_group: int) -> int:
    for cand in (4, 2, 1):
        if gqa_group % cand == 0:
            return cand
    return 1


def _get_compiled_phase1(head_dim: int, block_size: int, gqa_group: int, causal: bool):
    gqa_per_cta = _choose_gqa_per_cta(gqa_group)
    key = (head_dim, block_size, gqa_group, gqa_per_cta, causal)
    compiled = _compiled_phase1_cache.get(key)
    if compiled is not None:
        return compiled
    kernel = Sm90KvOuterPhase1Kernel(
        head_dim=head_dim, block_size=block_size, gqa_group=gqa_group, gqa_per_cta=gqa_per_cta, causal=causal
    )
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
        cutlass.Int32(64),
        cutlass.Int32(gqa_group),
        cutlass.Int32(1),
        cutlass.Int32(64),
        cutlass.Float32(1.0),
        stream_fake,
    )
    _compiled_phase1_cache[key] = compiled
    return compiled


def _get_compiled_split_kv_prefill(head_dim: int, block_size: int, num_math_wgs: int, causal: bool, direct_output: bool):
    key = (head_dim, block_size, num_math_wgs, causal, direct_output)
    compiled = _compiled_split_kv_prefill_cache.get(key)
    if compiled is not None:
        return compiled
    kernel = Sm90SplitKvPrefillKernel(
        head_dim=head_dim,
        block_size=block_size,
        num_math_wgs=num_math_wgs,
        causal=causal,
        direct_output=direct_output,
    )
    q_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    k_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    v_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    qt_meta_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), 5), stride_order=(1, 0), assumed_align=4)
    ekv_meta_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), 3), stride_order=(1, 0), assumed_align=4)
    emask_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), _BM_Q), stride_order=(1, 0), assumed_align=4)
    out_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    lse_fake = make_fake_compact_tensor(cutlass.Float32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=4)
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
        qt_meta_fake,
        ekv_meta_fake,
        emask_fake,
        out_fake,
        lse_fake,
        po_fake,
        plse_fake,
        cutlass.Int32(1),
        cutlass.Int32(num_math_wgs),
        cutlass.Int32(1),
        cutlass.Int32(num_math_wgs),
        cutlass.Int32(1),
        cutlass.Int32(64),
        cutlass.Float32(1.0),
        stream_fake,
    )
    _compiled_split_kv_prefill_cache[key] = compiled
    return compiled


def _get_compiled_decode_tma(head_dim: int, gqa_group: int, causal: bool):
    key = (head_dim, gqa_group, causal)
    compiled = _compiled_decode_tma_cache.get(key)
    if compiled is not None:
        return compiled
    kernel = Sm90KvOuterDecodeTmaKernel(head_dim=head_dim, gqa_group=gqa_group, causal=causal)
    q_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    k_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    v_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    bids_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=4)
    meta_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), 3), stride_order=(1, 0), assumed_align=4)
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
        bids_fake,
        meta_fake,
        po_fake,
        plse_fake,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(64),
        cutlass.Int32(1),
        cutlass.Float32(1.0),
        stream_fake,
    )
    _compiled_decode_tma_cache[key] = compiled
    return compiled


def _get_compiled_decode_gather(head_dim: int, block_size: int, gqa_group: int, causal: bool):
    key = (head_dim, block_size, gqa_group, causal)
    compiled = _compiled_decode_gather_cache.get(key)
    if compiled is not None:
        return compiled
    kernel = Sm90KvOuterDecodeGatherKernel(head_dim=head_dim, block_size=block_size, gqa_group=gqa_group, causal=causal)
    q_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    k_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    v_fake = make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), cute.sym_int(), head_dim), stride_order=(2, 1, 0), assumed_align=16)
    bids_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), cute.sym_int()), stride_order=(1, 0), assumed_align=4)
    meta_fake = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(), 3), stride_order=(1, 0), assumed_align=4)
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
        bids_fake,
        meta_fake,
        po_fake,
        plse_fake,
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Float32(1.0),
        stream_fake,
    )
    _compiled_decode_gather_cache[key] = compiled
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
    schedule: KvOuterSchedule | SplitKvPrefillSchedule | None = None,
    workspace: KvOuterWorkspace | None = None,
    return_lse: bool = False,
    decode_fast_path: bool = True,
    schedule_mode: str = "auto",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Two-phase atomic-free Hopper SM90 block-sparse attention (Decode + Prefill).

    Supports three dispatch modes via ``schedule_mode``:
    - ``"auto"`` (default): uses GQA-head-packed Decode fast-path for small-query decode
      (``T_q <= 64, max_seqlen_q <= 4``), and 384-thread 2-Math-WG in-register Split-KV
      Prefill (``Sm90SplitKvPrefillKernel``) for prefill when ``schedule`` is not a
      ``KvOuterSchedule``.
    - ``"split_kv"``: explicitly selects ``Sm90SplitKvPrefillKernel`` (2-Math-WG TMA K/V
      sharing + 100% in-register online softmax, atomic-free Phase 2 merge when ``num_splits > 1``).
    - ``"kv_outer"``: explicitly selects true KV-Outer ``Sm90KvOuterPhase1Kernel`` +
      atomic-free Phase 2 merge.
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
    gqa_group = H_q // H_kv

    if schedule_mode not in ("auto", "split_kv", "kv_outer"):
        raise ValueError(f"schedule_mode must be 'auto', 'split_kv', or 'kv_outer', got {schedule_mode!r}")

    # --- Fast Path 1: GQA-Head-Packed Decode (zero schedule build, in-register online softmax) ---
    if schedule is None and decode_fast_path and schedule_mode == "auto" and T_q <= 64 and gqa_group <= 64:
        if block_size is None:
            raise ValueError("block_size is required when schedule and BlockIndexerResult are not provided")
        cu_q_t = as_boundaries((0, T_q) if cu_seqlens_q is None else cu_seqlens_q, name="cu_seqlens_q")
        cu_k_t = as_boundaries((0, T_k) if cu_seqlens_k is None else cu_seqlens_k, name="cu_seqlens_k")
        max_q_len = max(b - a for a, b in zip(cu_q_t, cu_q_t[1:]))
        if max_q_len <= 4 and block_size in (4, 8, 16, 32, 64):
            batch = len(cu_q_t) - 1
            offsets_t = (
                (0,) * batch
                if q_causal_offsets is None
                else _as_nonnegative(q_causal_offsets, entries=batch, name="q_causal_offsets")
            )
            top_k = int(block_ids_t.shape[1])
            if num_splits is None:
                # Target >= 78 CTAs across (num_splits, T_q, H_kv) while keeping >= 1 block per split.
                target_splits = max(1, (78 + T_q * H_kv - 1) // (T_q * H_kv))
                eff_splits = max(1, min(32, target_splits, top_k))
            else:
                eff_splits = max(1, min(int(num_splits), top_k))

            if workspace is None:
                workspace = KvOuterWorkspace.allocate(
                    max_splits=eff_splits, total_queries=T_q, num_q_heads=H_q, head_dim=D, device=q.device
                )
            elif (
                workspace.max_splits < eff_splits
                or workspace.total_queries != T_q
                or workspace.num_q_heads != H_q
                or workspace.head_dim != D
                or workspace.device != q.device
            ):
                raise ValueError("workspace dimensions or device do not match inputs")

            decode_meta = workspace._decode_meta
            if decode_meta is None or decode_meta.shape != (T_q, 3):
                decode_meta = workspace.prepare_decode_meta(cu_q_t, cu_k_t, offsets_t)

            po_view = workspace.partial_o[:eff_splits]
            plse_view = workspace.partial_lse[:eff_splits]
            plse_view.fill_(_NEG_INF)

            if block_size == _BN_KV:
                dec_kernel = _get_compiled_decode_tma(D, gqa_group, bool(causal))
                dec_kernel(
                    q,
                    k,
                    v,
                    block_ids_t,
                    decode_meta,
                    po_view,
                    plse_view,
                    cutlass.Int32(eff_splits),
                    cutlass.Int32(T_q),
                    cutlass.Int32(H_kv),
                    cutlass.Int32(T_k),
                    cutlass.Int32(top_k),
                    cutlass.Float32(float(sm_scale) * _LOG2E),
                )
            else:
                dec_kernel = _get_compiled_decode_gather(D, block_size, gqa_group, bool(causal))
                dec_kernel(
                    q,
                    k,
                    v,
                    block_ids_t,
                    decode_meta,
                    po_view,
                    plse_view,
                    cutlass.Int32(eff_splits),
                    cutlass.Int32(T_q),
                    cutlass.Int32(H_kv),
                    cutlass.Int32(top_k),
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

    # --- Fast Path 2: 384-Thread 2-Math-WG In-Register Split-KV Prefill ---
    use_split_kv = isinstance(schedule, SplitKvPrefillSchedule) or (
        schedule is None and schedule_mode in ("auto", "split_kv")
    )
    if use_split_kv:
        if schedule is None:
            if block_size is None:
                raise ValueError("block_size is required when schedule and BlockIndexerResult are not provided")
            if cu_seqlens_q is None:
                cu_seqlens_q = (0, T_q)
            if cu_seqlens_k is None:
                cu_seqlens_k = (0, T_k)
            schedule = build_split_kv_prefill_schedule(
                block_ids_t,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                block_size=block_size,
                q_causal_offsets=q_causal_offsets,
            )
        num_math_wgs = 2 if (gqa_group % 2 == 0) else 1
        head_groups = H_q // num_math_wgs
        if num_splits is None:
            # Use direct single-pass output (0 partial_O memory!) whenever Q-tiles * head_groups saturates H20 SMs.
            base_ctas = schedule.num_q_tiles * head_groups
            eff_splits = 1 if base_ctas >= 78 else max(1, min(8, (78 + base_ctas - 1) // max(1, base_ctas)))
        else:
            eff_splits = max(1, int(num_splits))

        direct_out = eff_splits == 1
        if workspace is None:
            if direct_out:
                out_t = torch.empty((T_q, H_q, D), dtype=torch.bfloat16, device=q.device)
                lse_t = torch.empty((T_q, H_q), dtype=torch.float32, device=q.device)
                po_view = torch.empty((1, 1, 1, D), dtype=torch.float32, device=q.device)
                plse_view = torch.empty((1, 1, 1), dtype=torch.float32, device=q.device)
            else:
                workspace = KvOuterWorkspace.allocate(
                    max_splits=eff_splits, total_queries=T_q, num_q_heads=H_q, head_dim=D, device=q.device
                )
                out_t, lse_t = workspace.out, workspace.lse
                po_view = workspace.partial_o[:eff_splits]
                plse_view = workspace.partial_lse[:eff_splits]
        else:
            if (
                (not direct_out and workspace.max_splits < eff_splits)
                or workspace.total_queries != T_q
                or workspace.num_q_heads != H_q
                or workspace.head_dim != D
                or workspace.device != q.device
            ):
                raise ValueError("workspace dimensions or device do not match inputs/schedule")
            out_t, lse_t = workspace.out, workspace.lse
            po_view = workspace.partial_o[:eff_splits] if not direct_out else workspace.partial_o[:1]
            plse_view = workspace.partial_lse[:eff_splits] if not direct_out else workspace.partial_lse[:1]

        if not direct_out:
            plse_view.fill_(_NEG_INF)

        compiled_skv = _get_compiled_split_kv_prefill(D, schedule.block_size, num_math_wgs, bool(causal), direct_out)
        compiled_skv(
            q,
            k,
            v,
            schedule.q_tile_meta,
            schedule.edge_kv_meta,
            schedule.edge_masks,
            out_t,
            lse_t,
            po_view,
            plse_view,
            cutlass.Int32(schedule.num_q_tiles),
            cutlass.Int32(H_q),
            cutlass.Int32(H_kv),
            cutlass.Int32(gqa_group),
            cutlass.Int32(eff_splits),
            cutlass.Int32(T_k),
            cutlass.Float32(float(sm_scale) * _LOG2E),
        )
        if not direct_out:
            phase2 = _get_compiled_phase2(D, bool(return_lse))
            phase2(
                po_view,
                plse_view,
                out_t,
                lse_t,
                cutlass.Int32(eff_splits),
                cutlass.Int32(T_q),
                cutlass.Int32(H_q),
            )
        if return_lse:
            return out_t, lse_t
        return out_t

    # --- General / Explicit KV-Outer Path: 3-Warp TMA K/V/Q + Atomic-Free Two-Phase ---
    if schedule is None:
        if block_size is None:
            raise ValueError("block_size is required when schedule and BlockIndexerResult are not provided")
        if cu_seqlens_q is None:
            cu_seqlens_q = (0, T_q)
        if cu_seqlens_k is None:
            cu_seqlens_k = (0, T_k)
        if num_splits is None:
            gqa_blocks = gqa_group // _choose_gqa_per_cta(gqa_group)
            target_ctas = 78
            num_splits = max(1, min(16, (target_ctas + H_kv * gqa_blocks - 1) // (H_kv * gqa_blocks)))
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
        phase1 = _get_compiled_phase1(D, schedule.block_size, gqa_group, bool(causal))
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
            cutlass.Int32(T_q),
            cutlass.Int32(H_q),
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
        k_seq = k[ks:ke].float().repeat_interleave(group, dim=1)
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
            q_row = q[q_glob].float()
            k_sel = k_seq[toks]
            v_sel = v_seq[toks]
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
    "SplitKvPrefillSchedule",
    "Sm90KvOuterDecodeGatherKernel",
    "Sm90KvOuterDecodeTmaKernel",
    "Sm90KvOuterPhase1Kernel",
    "Sm90KvOuterPhase2MergeKernel",
    "Sm90SplitKvPrefillKernel",
    "build_kv_outer_schedule",
    "build_split_kv_prefill_schedule",
    "reference_block_sparse_attn",
    "sm90_kv_outer_sparse_attn",
]
