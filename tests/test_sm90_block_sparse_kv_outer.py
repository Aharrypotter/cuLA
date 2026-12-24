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


@pytest.mark.parametrize("block_size", [16, 64])
def test_e2e_zero_sync_gpu_schedule_and_cuda_graph_prefill(block_size: int):
    """End-to-end Stage A -> SM90 GPU schedule builder -> Split-KV Prefill: 0 D2H sync & CUDA Graph safe."""
    from cula.ops.hybrid.sm90 import (
        BlockIndexerWorkspace,
        SplitKvPrefillPlan,
        SplitKvPrefillScheduleWorkspace,
        build_split_kv_prefill_schedule,
    )

    device = _require_sm90()
    torch.manual_seed(1234 + block_size)
    cu_q = (0, 96, 230)
    cu_k_tok = (0, 512, 1280)
    cu_k_blk = tuple(x // block_size for x in cu_k_tok)
    offsets = (0, 128)
    top_k = 12
    H_q, H_kv, D = 16, 4, 128

    idx_plan = BlockIndexerPlan.from_cu_seqlens(cu_q, cu_k_blk, top_k=top_k, block_size=block_size, q_causal_offsets=offsets)
    idx_ws = BlockIndexerWorkspace.from_plan(idx_plan, device)
    s_plan = SplitKvPrefillPlan.from_cu_seqlens(
        cu_q, cu_k_tok, block_size=block_size, top_k=top_k, q_causal_offsets=offsets, causal=True
    )
    s_ws = SplitKvPrefillScheduleWorkspace.from_plan(s_plan, device)
    a_ws = KvOuterWorkspace.allocate(max_splits=1, total_queries=cu_q[-1], num_q_heads=H_q, head_dim=D, device=device)

    qi = torch.randn(cu_q[-1], 4, D, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(cu_k_blk[-1], 1, D, dtype=torch.bfloat16, device=device)
    q = torch.randn(cu_q[-1], H_q, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(cu_k_tok[-1], H_kv, D, dtype=torch.bfloat16, device=device)
    v = torch.randn(cu_k_tok[-1], H_kv, D, dtype=torch.bfloat16, device=device)

    # Warmup outside sync check / graph capture
    idx0 = sm90_msa_select(qi, kbar, plan=idx_plan, workspace=idx_ws)
    sm90_kv_outer_sparse_attn(q, k, v, idx0, num_splits=1, schedule_workspace=s_ws, workspace=a_ws, return_lse=True)
    torch.cuda.synchronize()

    # Zero-D2H sync check with fresh tensors on the ENTIRE Stage A -> GPU Sched -> Stage B chain
    qi_f = torch.randn_like(qi)
    q_f = torch.randn_like(q)
    torch.cuda.set_sync_debug_mode("error")
    try:
        idx_f = sm90_msa_select(qi_f, kbar, plan=idx_plan, workspace=idx_ws)
        sched_f = build_split_kv_prefill_schedule(
            idx_f.block_ids,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k_tok,
            block_size=block_size,
            q_causal_offsets=offsets,
            causal=True,
            schedule_workspace=s_ws,
        )
        sm90_kv_outer_sparse_attn(q_f, k, v, idx_f, schedule=sched_f, num_splits=1, workspace=a_ws, return_lse=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    # Full E2E CUDA Graph capture (Indexer + GPU Schedule Builder + Split-KV Prefill!)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_idx = sm90_msa_select(qi, kbar, plan=idx_plan, workspace=idx_ws)
        g_out, g_lse = sm90_kv_outer_sparse_attn(
            q, k, v, g_idx, num_splits=1, schedule_workspace=s_ws, workspace=a_ws, return_lse=True
        )

    qi_new = torch.randn_like(qi)
    q_new = torch.randn_like(q)
    qi.copy_(qi_new)
    q.copy_(q_new)
    g.replay()
    torch.cuda.synchronize()

    ref_out, ref_lse = reference_block_sparse_attn(
        q_new,
        k,
        v,
        idx_ws.block_ids,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k_tok,
        block_size=block_size,
        q_causal_offsets=offsets,
        causal=True,
    )
    _assert_attn_close(g_out, g_lse, ref_out, ref_lse)


@pytest.mark.parametrize("block_size", [16, 64])
def test_autoregressive_decode_workspace_offset_refresh_and_large_batch_direct_out(block_size: int):
    """Verify KvOuterWorkspace refreshes decode_meta across autoregressive steps & large-batch direct_output."""
    device = _require_sm90()
    torch.manual_seed(2027 + block_size)
    H_q, H_kv, D = 16, 4, 128

    # 1. Autoregressive step t -> t+1 reusing the SAME KvOuterWorkspace with changing q_causal_offsets
    cu_q = (0, 1, 2)
    cu_k = (0, 512, 1024)
    q = torch.randn(2, H_q, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(1024, H_kv, D, dtype=torch.bfloat16, device=device)
    v = torch.randn(1024, H_kv, D, dtype=torch.bfloat16, device=device)
    # Choose blocks that straddle the moving causal boundary
    bids = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int32, device=device)
    ws = KvOuterWorkspace.allocate(max_splits=4, total_queries=2, num_q_heads=H_q, head_dim=D, device=device)

    for step_off in ((block_size - 1, block_size + 5), (2 * block_size + 3, 3 * block_size - 1)):
        out, lse = sm90_kv_outer_sparse_attn(
            q, k, v, bids, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, block_size=block_size, q_causal_offsets=step_off,
            num_splits=2, workspace=ws, return_lse=True,
        )
        ref_out, ref_lse = reference_block_sparse_attn(
            q, k, v, bids, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, block_size=block_size, q_causal_offsets=step_off, causal=True
        )
        _assert_attn_close(out, lse, ref_out, ref_lse)

    # 2. Large-batch Decode (B=96 > 64) auto-dispatches to Decode fast-path with eff_splits==1 (direct_output=True!)
    batch = 96
    seq_k = 256
    cu_qb = tuple(range(batch + 1))
    cu_kb = tuple(i * seq_k for i in range(batch + 1))
    off_b = tuple(seq_k - 1 for _ in range(batch))
    qb = torch.randn(batch, H_q, D, dtype=torch.bfloat16, device=device)
    kb = torch.randn(batch * seq_k, H_kv, D, dtype=torch.bfloat16, device=device)
    vb = torch.randn(batch * seq_k, H_kv, D, dtype=torch.bfloat16, device=device)
    n_blk = seq_k // block_size
    # Unique block IDs per row (plus a few -1 empty slots on row 0 to verify zero-NaN direct_output epilogue)
    bids_b = torch.arange(min(4, n_blk), dtype=torch.int32, device=device).unsqueeze(0).expand(batch, -1).contiguous()
    bids_b[0].fill_(-1)
    out_b, lse_b = sm90_kv_outer_sparse_attn(
        qb, kb, vb, bids_b, cu_seqlens_q=cu_qb, cu_seqlens_k=cu_kb, block_size=block_size,
        q_causal_offsets=off_b, return_lse=True,
    )
    assert torch.all(out_b[0] == 0)
    assert torch.all(torch.isneginf(lse_b[0]))
    ref_b, ref_lb = reference_block_sparse_attn(
        qb, kb, vb, bids_b, cu_seqlens_q=cu_qb, cu_seqlens_k=cu_kb, block_size=block_size, q_causal_offsets=off_b, causal=True
    )
    _assert_attn_close(out_b, lse_b, ref_b, ref_lb)


@pytest.mark.parametrize("H_q,H_kv", [(12, 4), (24, 4)])
def test_non_pow2_gqa_and_duplicate_future_blocks_hardening(H_q: int, H_kv: int):
    """Verify odd/non-pow2 GQA groups (3, 6), future-block causal filtering, and duplicate block_id dedup."""
    device = _require_sm90()
    torch.manual_seed(404 + H_q)
    D = 128
    cu_q = (0, 5, 140)
    cu_k = (0, 64, 576)  # seq 0 has 64 keys, seq 1 has 512 keys
    q = torch.randn(140, H_q, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(576, H_kv, D, dtype=torch.bfloat16, device=device)
    v = torch.randn(576, H_kv, D, dtype=torch.bfloat16, device=device)
    # Intentionally include duplicates (0, 0), future blocks (7 for early rows), and all-empty rows (seq 0)
    bids = torch.tensor([0, 0, 1, 2, 7, -1], dtype=torch.int32, device=device).unsqueeze(0).expand(140, -1).contiguous()
    bids[:5].fill_(-1)

    for bsz in (16, 64):
        out, lse = sm90_kv_outer_sparse_attn(
            q, k, v, bids, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, block_size=bsz,
            causal=True, num_splits=1, return_lse=True,
        )
        assert torch.all(out[:5] == 0)
        assert torch.all(torch.isneginf(lse[:5]))
        ref_out, ref_lse = reference_block_sparse_attn(
            q, k, v, bids, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, block_size=bsz, causal=True
        )
        _assert_attn_close(out, lse, ref_out, ref_lse)

