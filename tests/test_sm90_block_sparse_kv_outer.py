# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Correctness, determinism, Stage A->B end-to-end, and CUDA Graph tests for SM90 KV-Outer sparse attention."""

from __future__ import annotations

import pytest
import torch

from cula.ops.hybrid.sm90 import (
    BlockIndexerPlan,
    BlockSparseIndexCache,
    KvOuterWorkspace,
    build_kv_outer_schedule,
    reference_block_sparse_attn,
    sm90_dsa_select,
    sm90_kv_outer_sparse_attn,
    sm90_msa_select,
)


def _require_sm90() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("Hopper SM90 required")
    return torch.device("cuda:0")


def _assert_attn_close(out: torch.Tensor, lse: torch.Tensor, ref_out: torch.Tensor, ref_lse: torch.Tensor) -> None:
    assert not torch.isnan(out).any(), "NaN in attention output"
    assert not torch.isnan(lse).any(), "NaN in attention LSE"
    torch.testing.assert_close(out.float(), ref_out.float(), atol=2.5e-2, rtol=2e-2)
    valid_lse = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), valid_lse)
    if valid_lse.any():
        torch.testing.assert_close(lse[valid_lse], ref_lse[valid_lse], atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize("schedule_mode", ["split_kv", "kv_outer"])
@pytest.mark.parametrize("block_size", [4, 16, 64])
@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("H_q,H_kv", [(8, 8), (16, 2)])
def test_kv_outer_prefill_packed_varlen_and_offsets(schedule_mode: str, block_size: int, D: int, H_q: int, H_kv: int):
    device = _require_sm90()
    torch.manual_seed(42 + block_size + D + H_q)
    # Packed 3-sequence workload with non-multiple-of-64 lengths and non-zero causal offsets
    cu_q = (0, 23, 97, 210)
    k_lens_tok = (256, 384, 512)
    cu_k_tok = (0, 256, 640, 1152)
    cu_k_blk = tuple(x // block_size for x in cu_k_tok)
    offsets = (0, 128, 192)
    top_k = min(16, 256 // block_size)

    idx_plan = BlockIndexerPlan.from_cu_seqlens(cu_q, cu_k_blk, top_k=top_k, block_size=block_size, q_causal_offsets=offsets)
    qi = torch.randn(idx_plan.total_queries, 8, D, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(idx_plan.total_blocks, 1, D, dtype=torch.bfloat16, device=device)
    weights = torch.randn(idx_plan.total_queries, 8, dtype=torch.float32, device=device)
    idx_res = sm90_dsa_select(qi, kbar, weights, plan=idx_plan, sm_scale=D**-0.5)

    q = torch.randn(idx_plan.total_queries, H_q, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(cu_k_tok[-1], H_kv, D, dtype=torch.bfloat16, device=device)
    v = torch.randn(cu_k_tok[-1], H_kv, D, dtype=torch.bfloat16, device=device)

    splits = 1 if schedule_mode == "split_kv" else 4
    out, lse = sm90_kv_outer_sparse_attn(q, k, v, idx_res, num_splits=splits, schedule_mode=schedule_mode, return_lse=True)
    ref_out, ref_lse = reference_block_sparse_attn(
        q,
        k,
        v,
        idx_res.block_ids,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k_tok,
        block_size=block_size,
        q_causal_offsets=offsets,
        causal=True,
    )
    _assert_attn_close(out, lse, ref_out, ref_lse)


@pytest.mark.parametrize("block_size", [4, 16, 64])
@pytest.mark.parametrize("num_splits", [1, 4, 8, 16])
def test_kv_outer_long_context_decode_atomic_free_determinism(block_size: int, num_splits: int):
    device = _require_sm90()
    torch.manual_seed(909 + block_size + num_splits)
    # Long-context Decode across TMA (block_size=64) and Gather (block_size=4/16) GQA-packed fast paths
    cu_q = (0, 1, 2, 4)  # mixes single-token decode (seq 0,1) and MTP-2 decode (seq 2)
    cu_k_tok = (0, 4096, 8192, 12288)
    cu_k_blk = tuple(x // block_size for x in cu_k_tok)
    offsets = (4095, 4095, 4094)
    H_q, H_kv, D = 32, 4, 128
    top_k = min(128, 4096 // block_size)

    idx_plan = BlockIndexerPlan.from_cu_seqlens(cu_q, cu_k_blk, top_k=top_k, block_size=block_size, q_causal_offsets=offsets)
    qi = torch.randn(4, 4, D, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(cu_k_blk[-1], 1, D, dtype=torch.bfloat16, device=device)
    idx_res = sm90_msa_select(qi, kbar, plan=idx_plan, sm_scale=D**-0.5)

    q = torch.randn(4, H_q, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(12288, H_kv, D, dtype=torch.bfloat16, device=device)
    v = torch.randn(12288, H_kv, D, dtype=torch.bfloat16, device=device)

    out1, lse1 = sm90_kv_outer_sparse_attn(q, k, v, idx_res, num_splits=num_splits, return_lse=True)
    out2, lse2 = sm90_kv_outer_sparse_attn(q, k, v, idx_res, num_splits=num_splits, return_lse=True)
    # Atomic-free accumulation guarantees bitwise-identical outputs across repeated runs
    assert torch.equal(out1, out2)
    assert torch.equal(lse1, lse2)

    ref_out, ref_lse = reference_block_sparse_attn(
        q,
        k,
        v,
        idx_res.block_ids,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k_tok,
        block_size=block_size,
        q_causal_offsets=offsets,
        causal=True,
    )
    _assert_attn_close(out1, lse1, ref_out, ref_lse)


def test_kv_outer_empty_causal_rows_noncausal_and_index_cache_cuda_graph():
    device = _require_sm90()
    torch.manual_seed(202612)
    # 1. All-empty causal rows (pos 0, 1, 2 with block_size=4 -> 0 valid blocks): must output 0.0 and -inf, no NaN
    cu_q0 = (0, 3)
    cu_k0 = (0, 64)
    empty_ids = torch.full((3, 8), -1, dtype=torch.int32, device=device)
    q0 = torch.randn(3, 8, 64, dtype=torch.bfloat16, device=device)
    k0 = torch.randn(64, 2, 64, dtype=torch.bfloat16, device=device)
    v0 = torch.randn(64, 2, 64, dtype=torch.bfloat16, device=device)
    out0, lse0 = sm90_kv_outer_sparse_attn(
        q0, k0, v0, empty_ids, cu_seqlens_q=cu_q0, cu_seqlens_k=cu_k0, block_size=4, return_lse=True
    )
    assert torch.all(out0 == 0)
    assert torch.all(torch.isneginf(lse0))

    # 2. Non-causal mode + IndexCache reuse across layers + CUDA Graph capture & replay
    block_size = 16
    cu_q = (0, 96)
    cu_k_tok = (0, 512)
    cu_k_blk = (0, 32)
    H_q, H_kv, D = 16, 4, 128

    plan = BlockIndexerPlan.from_cu_seqlens(cu_q, cu_k_blk, top_k=12, block_size=block_size, q_causal_offsets=(416,))
    cache = BlockSparseIndexCache()
    qi = torch.randn(96, 8, D, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(32, 1, D, dtype=torch.bfloat16, device=device)
    w = torch.randn(96, 8, dtype=torch.float32, device=device)
    idx_l0 = sm90_dsa_select(qi, kbar, w, plan=plan, index_cache=cache, cache_key="grp0")
    idx_l1 = sm90_dsa_select(qi, kbar, w, plan=plan, index_cache=cache, cache_key="grp0")
    assert idx_l1.reused_from == "grp0"

    q = torch.randn(96, H_q, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(512, H_kv, D, dtype=torch.bfloat16, device=device)
    v = torch.randn(512, H_kv, D, dtype=torch.bfloat16, device=device)

    sched = build_kv_outer_schedule(
        idx_l1.block_ids,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k_tok,
        block_size=block_size,
        q_causal_offsets=(416,),
        num_splits=4,
    )
    ws = KvOuterWorkspace.allocate(max_splits=sched.num_splits, total_queries=96, num_q_heads=H_q, head_dim=D, device=device)

    # Warmup before CUDA Graph capture
    sm90_kv_outer_sparse_attn(q, k, v, idx_l1, causal=False, schedule=sched, workspace=ws, return_lse=True)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_out, g_lse = sm90_kv_outer_sparse_attn(q, k, v, idx_l1, causal=False, schedule=sched, workspace=ws, return_lse=True)

    q_new = torch.randn_like(q)
    k_new = torch.randn_like(k)
    v_new = torch.randn_like(v)
    q.copy_(q_new)
    k.copy_(k_new)
    v.copy_(v_new)
    g.replay()
    torch.cuda.synchronize()

    ref_out, ref_lse = reference_block_sparse_attn(
        q_new,
        k_new,
        v_new,
        idx_l1.block_ids,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k_tok,
        block_size=block_size,
        q_causal_offsets=(416,),
        causal=False,
    )
    _assert_attn_close(g_out, g_lse, ref_out, ref_lse)
