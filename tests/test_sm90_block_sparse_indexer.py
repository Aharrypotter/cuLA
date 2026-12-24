# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Correctness, determinism, IndexCache, and CUDA Graph tests for SM90 fused block indexer."""

from __future__ import annotations

import pytest
import torch

from cula.hybrid.dsa import DsaSelectionPlan, DsaSelectionWorkspace, cudnn_dsa_select
from cula.ops.hybrid.sm90 import (
    BlockIndexerPlan,
    BlockIndexerWorkspace,
    BlockSparseIndexCache,
    reference_block_indexer,
    sm90_block_indexer,
    sm90_dsa_select,
    sm90_msa_select,
)
from cula.ops.hybrid.sm90.block_indexer import _compiled_indexer_cache


def _require_sm90() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.get_device_capability(0) != (9, 0):
        pytest.skip("Hopper SM90 required")
    return torch.device("cuda:0")


def _assert_topk_match(
    got_ids: torch.Tensor,
    got_scores: torch.Tensor,
    ref_ids: torch.Tensor,
    ref_scores: torch.Tensor,
    *,
    atol: float = 2e-2,
    rtol: float = 2e-3,
    exact_ties: bool = False,
) -> None:
    assert got_ids.shape == ref_ids.shape
    assert got_scores.shape == ref_scores.shape
    got_ids_c = got_ids.cpu()
    got_sc_c = got_scores.cpu()
    ref_ids_c = ref_ids.cpu()
    ref_sc_c = ref_scores.cpu()

    assert not torch.isnan(got_sc_c).any(), "NaN detected in indexer scores"
    for row in range(got_ids_c.shape[0]):
        g_valid = got_ids_c[row] >= 0
        r_valid = ref_ids_c[row] >= 0
        assert torch.equal(g_valid, r_valid), f"row {row}: valid mask mismatch"
        assert torch.all(got_ids_c[row][~g_valid] == -1), f"row {row}: invalid id != -1"
        assert torch.all(torch.isneginf(got_sc_c[row][~g_valid])), f"row {row}: invalid score != -inf"
        if not g_valid.any():
            continue
        g_sc = got_sc_c[row][g_valid]
        r_sc = ref_sc_c[row][r_valid]
        # Verify descending order on output
        if g_sc.numel() > 1:
            assert torch.all(g_sc[:-1] >= g_sc[1:]), f"row {row}: scores not descending"
        torch.testing.assert_close(g_sc, r_sc, atol=atol, rtol=rtol)
        if exact_ties:
            assert torch.equal(got_ids_c[row][g_valid], ref_ids_c[row][r_valid]), (
                f"row {row}: exact tie-break ID mismatch: got {got_ids_c[row][g_valid].tolist()} "
                f"vs ref {ref_ids_c[row][r_valid].tolist()}"
            )
        else:
            # Allow tie swaps only when scores are within BF16 rounding noise near the cutoff
            g_set = set(got_ids_c[row][g_valid].tolist())
            r_set = set(ref_ids_c[row][r_valid].tolist())
            if g_set != r_set:
                cutoff = r_sc[-1].item()
                diff_ids = g_set ^ r_set
                for bid in diff_ids:
                    # Any boundary swap must be within floating-point rounding of the cutoff score
                    idx_g = (got_ids_c[row] == bid).nonzero(as_tuple=False)
                    if idx_g.numel() > 0:
                        assert abs(got_sc_c[row, idx_g[0, 0]].item() - cutoff) <= atol + rtol * abs(cutoff)


@pytest.mark.parametrize("H", [1, 4, 6, 8, 16, 32, 64])
@pytest.mark.parametrize("D", [64, 128])
def test_dsa_heads_and_dims(H: int, D: int):
    device = _require_sm90()
    torch.manual_seed(100 + H * 7 + D)
    cu_q = (0, 19, 55, 130)
    cu_k = (0, 13, 37, 290)  # non-aligned k_start offsets (0, 13, 50)
    offsets = (0, 20, 64)
    plan = BlockIndexerPlan.from_cu_seqlens(cu_q, cu_k, top_k=32, block_size=4, q_causal_offsets=offsets)
    qi = torch.randn(plan.total_queries, H, D, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(plan.total_blocks, 1, D, dtype=torch.bfloat16, device=device)
    weights = torch.randn(plan.total_queries, H, dtype=torch.float32, device=device)

    res = sm90_block_indexer(qi, kbar, weights, plan=plan, sm_scale=D**-0.5, mode="dsa")
    ref_ids, ref_sc = reference_block_indexer(qi, kbar, weights, plan=plan, sm_scale=D**-0.5, mode="dsa")
    _assert_topk_match(res.block_ids, res.scores, ref_ids, ref_sc)


@pytest.mark.parametrize("block_size", [4, 16, 64])
@pytest.mark.parametrize("top_k", [4, 64, 512, 1024, 2048])
def test_block_sizes_and_large_topk(block_size: int, top_k: int):
    device = _require_sm90()
    torch.manual_seed(2026 + block_size + top_k)
    num_blocks = max(top_k + 300, 600)
    q_len = 20
    offset = num_blocks * block_size - q_len
    plan = BlockIndexerPlan.from_cu_seqlens(
        (0, q_len),
        (0, num_blocks),
        top_k=top_k,
        block_size=block_size,
        q_causal_offsets=(offset,),
    )
    H, D = 16, 128
    qi = torch.randn(q_len, H, D, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(num_blocks, 1, D, dtype=torch.bfloat16, device=device)
    weights = torch.randn(q_len, H, dtype=torch.bfloat16, device=device)

    res = sm90_dsa_select(qi, kbar, weights, plan=plan, sm_scale=0.125)
    ref_ids, ref_sc = reference_block_indexer(qi, kbar, weights, plan=plan, sm_scale=0.125, mode="dsa")
    _assert_topk_match(res.block_ids, res.scores, ref_ids, ref_sc)


@pytest.mark.parametrize("with_weights", [False, True])
@pytest.mark.parametrize("H", [1, 4, 16, 64])
def test_msa_exp_free_mode(with_weights: bool, H: int):
    device = _require_sm90()
    torch.manual_seed(777 + H + int(with_weights))
    cu_q = (0, 24, 60)
    cu_k = (0, 160, 420)
    offsets = (128, 64)
    plan = BlockIndexerPlan.from_cu_seqlens(cu_q, cu_k, top_k=64, block_size=16, q_causal_offsets=offsets)
    qi = torch.randn(plan.total_queries, H, 128, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(plan.total_blocks, 128, dtype=torch.bfloat16, device=device)
    weights = torch.randn(plan.total_queries, H, dtype=torch.float32, device=device) if with_weights else None

    res = sm90_msa_select(qi, kbar, weights, plan=plan, sm_scale=128**-0.5)
    ref_ids, ref_sc = reference_block_indexer(qi, kbar, weights, plan=plan, sm_scale=128**-0.5, mode="msa")
    _assert_topk_match(res.block_ids, res.scores, ref_ids, ref_sc)


def test_deterministic_tie_breaking_and_adversarial_monotonic_flushes():
    device = _require_sm90()
    # 1. Exact ties across > 512 blocks: smaller local block_id must win deterministically.
    plan = BlockIndexerPlan.from_cu_seqlens((0, 16), (0, 640), top_k=128, block_size=4, q_causal_offsets=(2544,))
    qi = torch.ones(16, 64, 128, dtype=torch.bfloat16, device=device)
    kbar = torch.ones(640, 1, 128, dtype=torch.bfloat16, device=device)
    weights = torch.ones(16, 64, dtype=torch.float32, device=device)
    res = sm90_dsa_select(qi, kbar, weights, plan=plan)
    expected_ids = torch.arange(128, dtype=torch.int32, device=device).unsqueeze(0).expand(16, -1)
    assert torch.equal(res.block_ids, expected_ids)

    # 2. Strictly increasing scores across 1024 blocks (worst-case multi-flush stress).
    plan2 = BlockIndexerPlan.from_cu_seqlens((0, 8), (0, 1024), top_k=256, block_size=4, q_causal_offsets=(4088,))
    qi2 = torch.ones(8, 8, 128, dtype=torch.bfloat16, device=device)
    scales = torch.arange(1, 1025, dtype=torch.float32, device=device) / 1024.0
    kbar2 = scales[:, None, None].expand(1024, 1, 128).to(torch.bfloat16).contiguous()
    w2 = torch.ones(8, 8, dtype=torch.float32, device=device)
    res2 = sm90_dsa_select(qi2, kbar2, w2, plan=plan2)
    ref_ids2, ref_sc2 = reference_block_indexer(qi2, kbar2, w2, plan=plan2, mode="dsa")
    _assert_topk_match(res2.block_ids, res2.scores, ref_ids2, ref_sc2, exact_ties=True)


def test_cross_sequence_nan_isolation():
    device = _require_sm90()
    torch.manual_seed(99)
    cu_q = (0, 16, 32)
    cu_k = (0, 20, 40)
    plan = BlockIndexerPlan.from_cu_seqlens(cu_q, cu_k, top_k=8, block_size=4)
    qi = torch.randn(32, 16, 128, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(40, 1, 128, dtype=torch.bfloat16, device=device)
    # Poison sequence 1's keys with NaN: sequence 0 must remain completely unaffected.
    kbar[20:].fill_(float("nan"))
    weights = torch.randn(32, 16, dtype=torch.float32, device=device)
    res = sm90_dsa_select(qi, kbar, weights, plan=plan)
    assert torch.isfinite(res.scores[:16][res.block_ids[:16] >= 0]).all()
    ref_plan0 = BlockIndexerPlan.from_cu_seqlens((0, 16), (0, 20), top_k=8, block_size=4)
    ref_ids0, ref_sc0 = reference_block_indexer(qi[:16], kbar[:20], weights[:16], plan=ref_plan0)
    _assert_topk_match(res.block_ids[:16], res.scores[:16], ref_ids0, ref_sc0)


def test_parity_with_cudnn_dsa_select():
    device = _require_sm90()
    torch.manual_seed(2026)
    cu_q = (0, 32, 160)
    cu_k = (0, 16, 200)
    offsets = (0, 64)
    dsa_plan = DsaSelectionPlan.from_cu_seqlens(cu_q, cu_k, top_k=64, block_size=4, q_causal_offsets=offsets)
    dsa_ws = DsaSelectionWorkspace.from_plan(dsa_plan, device)
    qi = torch.randn(dsa_plan.total_queries, 64, 128, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(dsa_plan.total_blocks, 1, 128, dtype=torch.bfloat16, device=device)
    weights = torch.randn(dsa_plan.total_queries, 64, dtype=torch.float32, device=device)

    cudnn_res = cudnn_dsa_select(qi, kbar, weights, plan=dsa_plan, workspace=dsa_ws, sm_scale=0.25, deterministic=True)
    sm90_res = sm90_dsa_select(qi, kbar, weights, plan=dsa_plan, sm_scale=0.25)

    # Sort cudnn output by (score desc, id asc) for comparison
    for row in range(dsa_plan.total_queries):
        c_ids = cudnn_res.block_ids[row].cpu()
        c_sc = cudnn_res.scores[row].cpu()
        s_ids = sm90_res.block_ids[row].cpu()
        s_sc = sm90_res.scores[row].cpu()
        c_valid = c_ids >= 0
        s_valid = s_ids >= 0
        assert int(c_valid.sum()) == int(s_valid.sum())
        if int(c_valid.sum()) > 0:
            assert set(c_ids[c_valid].tolist()) == set(s_ids[s_valid].tolist()), f"row {row} set mismatch"
            c_map = {int(i): float(v) for i, v in zip(c_ids[c_valid], c_sc[c_valid])}
            for bid, sc in zip(s_ids[s_valid].tolist(), s_sc[s_valid].tolist()):
                assert abs(sc - c_map[bid]) < 1e-3, f"row {row} bid={bid}: {sc} vs {c_map[bid]}"


def test_index_share_cache_and_cuda_graph():
    device = _require_sm90()
    torch.manual_seed(314)
    plan = BlockIndexerPlan.from_cu_seqlens((0, 64), (0, 256), top_k=64, block_size=4, q_causal_offsets=(512,))
    ws = BlockIndexerWorkspace.from_plan(plan, device)
    qi = torch.randn(64, 16, 128, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(256, 1, 128, dtype=torch.bfloat16, device=device)
    weights = torch.randn(64, 16, dtype=torch.float32, device=device)

    # 1. Cross-layer IndexCache zero recomputation
    cache = BlockSparseIndexCache()
    r0 = sm90_dsa_select(qi, kbar, weights, plan=plan, workspace=ws, index_cache=cache, cache_key="layer_group_0")
    assert r0.reused_from is None
    cache_size_before = len(_compiled_indexer_cache)
    # Passing garbage tensors on cache hit must NOT launch kernel or touch outputs
    r1 = sm90_dsa_select(
        torch.empty(0, device=device),
        torch.empty(0, device=device),
        torch.empty(0, device=device),
        plan=plan,
        index_cache=cache,
        cache_key="layer_group_0",
    )
    assert r1.reused_from == "layer_group_0"
    assert r1.block_ids.data_ptr() == r0.block_ids.data_ptr()
    r2 = sm90_dsa_select(qi, kbar, weights, plan=plan, cached_result=r0)
    assert r2.block_ids.data_ptr() == r0.block_ids.data_ptr()
    assert len(_compiled_indexer_cache) == cache_size_before

    # 2. CUDA Graph capture & replay with mutated inputs
    ws_graph = BlockIndexerWorkspace.from_plan(plan, device)
    # Warmup & pre-materialize tile table before capture
    sm90_dsa_select(qi, kbar, weights, plan=plan, workspace=ws_graph)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_res = sm90_dsa_select(qi, kbar, weights, plan=plan, workspace=ws_graph)

    qi_new = torch.randn_like(qi)
    kbar_new = torch.randn_like(kbar)
    weights_new = torch.randn_like(weights)
    qi.copy_(qi_new)
    kbar.copy_(kbar_new)
    weights.copy_(weights_new)
    g.replay()
    torch.cuda.synchronize()

    ref_ids, ref_sc = reference_block_indexer(qi_new, kbar_new, weights_new, plan=plan)
    _assert_topk_match(g_res.block_ids, g_res.scores, ref_ids, ref_sc)


def test_dsa_workspace_sm90_backend_routing():
    device = _require_sm90()
    torch.manual_seed(555)
    # Verify drop-in routing through DsaSelectionWorkspace(..., backend="sm90") and cudnn_dsa_select
    # with zero compact-logit scratch, including shapes cuDNN does not support (H=16, block_size=16).
    plan = DsaSelectionPlan.from_cu_seqlens((0, 32, 96), (0, 32, 96), top_k=16, block_size=16, q_causal_offsets=(64, 128))
    ws_sm90 = DsaSelectionWorkspace.from_plan(plan, device, backend="sm90")
    assert ws_sm90.backend == "sm90"
    assert ws_sm90.candidates.numel() == 0  # Zero compact-logit HBM scratch!

    qi = torch.randn(plan.total_queries, 16, 128, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(plan.total_blocks, 1, 128, dtype=torch.bfloat16, device=device)
    weights = torch.randn(plan.total_queries, 16, dtype=torch.float32, device=device)

    res = cudnn_dsa_select(qi, kbar, weights, plan=plan, workspace=ws_sm90, sm_scale=0.25, deterministic=True)
    ref_ids, ref_sc = reference_block_indexer(qi, kbar, weights, plan=plan, sm_scale=0.25, mode="dsa")
    _assert_topk_match(res.block_ids, res.scores, ref_ids, ref_sc)

    # Also verify backend="auto" resolves to "sm90" on Hopper
    ws_auto = DsaSelectionWorkspace.from_plan(plan, device, backend="auto")
    assert ws_auto.backend == "sm90"
    assert ws_auto.candidates.numel() == 0


@pytest.mark.parametrize("H", [3, 12, 24, 48])
def test_non_pow2_heads_and_negative_sm_scale(H: int):
    device = _require_sm90()
    torch.manual_seed(700 + H)
    # Mix empty-causal sequence (T_q=1, block_size=4 -> 0 valid blocks), T_q=1 decode, and packed varlen
    cu_q = (0, 1, 2, 19)
    cu_k = (0, 1, 80, 150)
    offsets = (0, 316, 40)
    plan = BlockIndexerPlan.from_cu_seqlens(cu_q, cu_k, top_k=24, block_size=4, q_causal_offsets=offsets)
    qi = torch.randn(plan.total_queries, H, 128, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(plan.total_blocks, 1, 128, dtype=torch.bfloat16, device=device)
    weights = torch.randn(plan.total_queries, H, dtype=torch.bfloat16, device=device)

    # Negative sm_scale exercises the non-folded ReLU(sm_scale * dot) path
    res = sm90_block_indexer(qi, kbar, weights, plan=plan, sm_scale=-0.125, mode="dsa")
    ref_ids, ref_sc = reference_block_indexer(qi, kbar, weights, plan=plan, sm_scale=-0.125, mode="dsa")
    _assert_topk_match(res.block_ids, res.scores, ref_ids, ref_sc)
    assert torch.all(res.block_ids[0] == -1)
    assert torch.all(torch.isneginf(res.scores[0]))


def test_many_packed_documents_and_zero_d2h_sync():
    device = _require_sm90()
    torch.manual_seed(808)
    # 128 packed variable-length documents (mix of tiny & medium) with large causal offsets
    doc_lens = [4 if i % 5 == 0 else (16 if i % 3 == 0 else 32) for i in range(128)]
    cu_q = [0]
    cu_k = [0]
    offsets = []
    for i, qlen in enumerate(doc_lens):
        off = 0 if i % 7 == 0 else 64 * (1 + (i % 4))
        cu_q.append(cu_q[-1] + qlen)
        cu_k.append(cu_k[-1] + (off + qlen) // 4 + 4)
        offsets.append(off)
    plan = BlockIndexerPlan.from_cu_seqlens(cu_q, cu_k, top_k=32, block_size=4, q_causal_offsets=offsets)
    ws = BlockIndexerWorkspace.from_plan(plan, device)
    qi0 = torch.randn(plan.total_queries, 16, 128, dtype=torch.bfloat16, device=device)
    k0 = torch.randn(plan.total_blocks, 1, 128, dtype=torch.bfloat16, device=device)
    w0 = torch.randn(plan.total_queries, 16, dtype=torch.bfloat16, device=device)

    # Warmup (compiles + prepares tile table)
    sm90_block_indexer(qi0, k0, w0, plan=plan, workspace=ws, mode="dsa")
    sm90_block_indexer(qi0, k0, None, plan=plan, workspace=ws, mode="msa")
    torch.cuda.synchronize()

    # Fresh input objects must run with ZERO D2H synchronization
    qi1 = torch.randn_like(qi0)
    k1 = torch.randn_like(k0)
    w1 = torch.randn_like(w0)
    torch.cuda.set_sync_debug_mode("error")
    try:
        res_dsa = sm90_block_indexer(qi1, k1, w1, plan=plan, workspace=ws, mode="dsa")
        res_msa = sm90_block_indexer(qi1, k1, None, plan=plan, workspace=ws, mode="msa")
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    ref_ids, ref_sc = reference_block_indexer(qi1, k1, None, plan=plan, mode="msa")
    _assert_topk_match(res_msa.block_ids, res_msa.scores, ref_ids, ref_sc)
    assert res_dsa.block_ids.shape == (plan.total_queries, 32)


def test_indexer_input_validation_errors():
    device = _require_sm90()
    plan = BlockIndexerPlan.from_cu_seqlens((0, 8), (0, 8), top_k=4, block_size=4)
    qi = torch.randn(8, 4, 128, dtype=torch.bfloat16, device=device)
    kbar = torch.randn(8, 1, 128, dtype=torch.bfloat16, device=device)
    w = torch.randn(8, 4, dtype=torch.float32, device=device)

    with pytest.raises(TypeError):
        sm90_block_indexer(qi.float(), kbar, w, plan=plan)
    with pytest.raises(ValueError):
        sm90_block_indexer(qi.transpose(0, 1).transpose(0, 1)[::1].as_strided((8, 4, 128), (128, 1024, 1)), kbar, w, plan=plan)
    with pytest.raises(ValueError):
        sm90_block_indexer(qi, kbar, None, plan=plan, mode="dsa")
    with pytest.raises(ValueError):
        BlockIndexerPlan.from_cu_seqlens((0, 8), (0, 8), top_k=4096, block_size=4)


def test_csa_cp_workspace_sm90_backend_single_rank():
    device = _require_sm90()
    import os
    import socket
    import torch.distributed as dist

    from cula.hybrid.csa_cp import CsaCPSelectionPlan, CsaCPSelectionWorkspace, cudnn_csa_select_cp

    created_pg = False
    if not dist.is_initialized():
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
        created_pg = True

    try:
        torch.manual_seed(919)
        global_cu = (0, 64, 192)
        cp_plan = CsaCPSelectionPlan.from_cu_seqlens(
            global_cu, rank=0, world_size=1, top_k=16, policy="contiguous"
        )
        ws_cp = CsaCPSelectionWorkspace.from_plan(cp_plan, device, selection_backend="sm90")
        assert ws_cp.selection is not None
        assert ws_cp.selection.backend == "sm90"
        assert ws_cp.selection.candidates.numel() == 0

        qi = torch.randn(192, 16, 128, dtype=torch.bfloat16, device=device)
        kbar = torch.randn(192 // 4, 1, 128, dtype=torch.bfloat16, device=device)
        weights = torch.randn(192, 16, dtype=torch.float32, device=device)
        out = cudnn_csa_select_cp(qi, kbar, weights, workspace=ws_cp, sm_scale=0.125, deterministic=True)
        ref_ids, ref_sc = reference_block_indexer(
            qi, kbar, weights, plan=cp_plan.selection, sm_scale=0.125, mode="dsa"
        )
        _assert_topk_match(out.block_ids, out.scores, ref_ids, ref_sc)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


