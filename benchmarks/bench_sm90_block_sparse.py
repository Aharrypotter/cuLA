# Copyright 2025-2026 Ant Group Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Reproducible Hopper SM90 benchmark for fused online block indexer (Stage A) & KV-Outer/Split-KV attention (Stage B).

Measures:
1. Stage A (``sm90_block_indexer``) vs ``cudnn_dsa_select``: latency, effective TFLOP/s, and peak VRAM
   (validating elimination of up to 8 GiB FP32 compact-logit HBM scratch), including 1M/CP4 & hybrid shapes.
2. Stage B Prefill (Stage A + zero-D2H-sync GPU schedule builder + ``Sm90SplitKvPrefillKernel``) vs Dense SDPA.
3. Stage B Decode (``Sm90KvOuterDecodeTmaKernel`` / ``Sm90KvOuterDecodeGatherKernel``) vs Dense SDPA.
"""

from __future__ import annotations

import argparse

import torch

from cula.hybrid.dsa import DsaSelectionPlan, DsaSelectionWorkspace, cudnn_dsa_select
from cula.ops.hybrid.sm90 import (
    BlockIndexerPlan,
    BlockIndexerWorkspace,
    KvOuterWorkspace,
    SplitKvPrefillPlan,
    SplitKvPrefillScheduleWorkspace,
    build_split_kv_prefill_schedule,
    sm90_block_indexer,
    sm90_kv_outer_sparse_attn,
    sm90_msa_select,
)


def _bench_ms(fn, *, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _run_stage_a(device: torch.device, include_1m: bool) -> None:
    print("\n=== Stage A: SM90 Fused Online Block Indexer vs cuDNN DSA ===")
    cases = [
        ("32K_H64_B4_K512", (0, 32768), (0, 8192), (0,), 64, 128, 4, 512, "dsa", True),
        ("128K_H64_B4_K512", (0, 131072), (0, 32768), (0,), 64, 128, 4, 512, "dsa", True),
        ("128K_H16_B16_K512_QSA", (0, 131072), (0, 8192), (0,), 16, 128, 16, 512, "dsa", False),
        ("128K_H4_B4_K512_CSA", (0, 131072), (0, 32768), (0,), 4, 128, 4, 512, "dsa", False),
        ("128K_H4_B64_K64_MSA", (0, 131072), (0, 2048), (0,), 4, 128, 64, 64, "msa", False),
        ("128K_H4_B64_K128_MSA", (0, 131072), (0, 2048), (0,), 4, 128, 64, 128, "msa", False),
    ]
    if include_1m:
        cases.append(("1M_CP4_rank3_H64_B4", (0, 262144), (0, 262144), (786432,), 64, 128, 4, 512, "dsa", True))

    for name, cu_q, cu_k, off, H, D, B, K, mode, has_cudnn in cases:
        T_q, T_k = cu_q[-1], cu_k[-1]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        qi = torch.randn(T_q, H, D, dtype=torch.bfloat16, device=device)
        kbar = torch.randn(T_k, 1, D, dtype=torch.bfloat16, device=device)
        w = torch.randn(T_q, H, dtype=torch.bfloat16, device=device) if mode == "dsa" else None
        plan = BlockIndexerPlan.from_cu_seqlens(cu_q, cu_k, top_k=K, block_size=B, q_causal_offsets=off)
        ws = BlockIndexerWorkspace.from_plan(plan, device)
        iters = 3 if T_q >= 262144 else 10
        warmup = 1 if T_q >= 262144 else 3
        t_sm90 = _bench_ms(lambda: sm90_block_indexer(qi, kbar, w, plan=plan, workspace=ws, mode=mode), warmup=warmup, iters=iters)
        peak_sm90_gb = torch.cuda.max_memory_allocated(device) / (1 << 30)
        meta_mb = ws.metadata_bytes / (1 << 20)
        avg_k = (off[0] + T_q / 2.0) / B
        tflops = 2.0 * T_q * avg_k * H * D / (t_sm90 * 1e-3) / 1e12
        line = f"{name:24s} | SM90={t_sm90:7.2f} ms ({tflops:5.1f} TF/s, peak={peak_sm90_gb:4.2f} GiB, meta={meta_mb:4.2f} MiB)"
        if has_cudnn:
            torch.cuda.reset_peak_memory_stats(device)
            dplan = DsaSelectionPlan.from_cu_seqlens(cu_q, cu_k, top_k=K, block_size=B, q_causal_offsets=off)
            dws = DsaSelectionWorkspace.from_plan(dplan, device, backend="cudnn")
            t_cd_det = _bench_ms(
                lambda: cudnn_dsa_select(qi, kbar, w, plan=dplan, workspace=dws, deterministic=True), warmup=warmup, iters=iters
            )
            t_cd_fast = _bench_ms(
                lambda: cudnn_dsa_select(qi, kbar, w, plan=dplan, workspace=dws, deterministic=False), warmup=warmup, iters=iters
            )
            peak_cd_gb = torch.cuda.max_memory_allocated(device) / (1 << 30)
            scratch_gb = dws.candidates.numel() * 4 / (1 << 30)
            line += (
                f" | cuDNN(det)={t_cd_det:7.2f} ms ({t_cd_det / t_sm90:.3f}x)"
                f" | cuDNN(fast)={t_cd_fast:7.2f} ms ({t_cd_fast / t_sm90:.3f}x)"
                f" | -VRAM={peak_cd_gb - peak_sm90_gb:4.2f} GiB (scratch={scratch_gb:.2f} GiB)"
            )
            del dws
        print(line)
        del qi, kbar, w, ws
        torch.cuda.empty_cache()


def _run_stage_b_prefill(device: torch.device) -> None:
    print("\n=== Stage B Prefill: Indexer + Zero-Sync GPU Schedule + Split-KV Prefill vs Dense SDPA ===")
    H_q, H_kv, D = 32, 4, 128
    for name, T, B, K in [
        ("Prefill_32K_MSA_B64_K32", 32768, 64, 32),
        ("Prefill_64K_MSA_B64_K64", 65536, 64, 64),
        ("Prefill_128K_MSA_B64_K64", 131072, 64, 64),
        ("Prefill_128K_MSA_B64_K128", 131072, 64, 128),
        ("Prefill_64K_QSA_B16_K128", 65536, 16, 128),
    ]:
        q = torch.randn(T, H_q, D, dtype=torch.bfloat16, device=device)
        k = torch.randn(T, H_kv, D, dtype=torch.bfloat16, device=device)
        v = torch.randn(T, H_kv, D, dtype=torch.bfloat16, device=device)
        n_seg = T // 64
        topic = torch.randn(n_seg, 4, D, dtype=torch.bfloat16, device=device)
        qi = (topic.repeat_interleave(64, dim=0) + 0.1 * torch.randn(T, 4, D, dtype=torch.bfloat16, device=device)).contiguous()
        kbar = torch.randn(T // B, 1, D, dtype=torch.bfloat16, device=device)

        iplan = BlockIndexerPlan.from_cu_seqlens((0, T), (0, T // B), top_k=K, block_size=B)
        iws = BlockIndexerWorkspace.from_plan(iplan, device)
        idx_res = sm90_msa_select(qi, kbar, plan=iplan, workspace=iws)
        splan = SplitKvPrefillPlan.from_cu_seqlens((0, T), (0, T), block_size=B, top_k=K, causal=True)
        sws = SplitKvPrefillScheduleWorkspace.from_plan(splan, device)
        ows = KvOuterWorkspace.allocate(max_splits=1, total_queries=T, num_q_heads=H_q, head_dim=D, device=device)

        t_idx = _bench_ms(lambda: sm90_msa_select(qi, kbar, plan=iplan, workspace=iws), warmup=2, iters=5)
        t_sch = _bench_ms(
            lambda: build_split_kv_prefill_schedule(
                idx_res.block_ids, cu_seqlens_q=(0, T), cu_seqlens_k=(0, T), block_size=B, schedule_workspace=sws
            ),
            warmup=2,
            iters=10,
        )
        sched = build_split_kv_prefill_schedule(
            idx_res.block_ids, cu_seqlens_q=(0, T), cu_seqlens_k=(0, T), block_size=B, schedule_workspace=sws
        )
        t_att = _bench_ms(
            lambda: sm90_kv_outer_sparse_attn(q, k, v, idx_res, schedule=sched, num_splits=1, workspace=ows),
            warmup=2,
            iters=5,
        )
        edges = int(sws.edge_counter.item())
        tflops = (edges * 4.0 * 64 * 64 * D * H_q) / (t_att * 1e-3) / 1e12

        qd = q.transpose(0, 1).unsqueeze(0)
        kd = k.transpose(0, 1).unsqueeze(0).repeat_interleave(H_q // H_kv, dim=1)
        vd = v.transpose(0, 1).unsqueeze(0).repeat_interleave(H_q // H_kv, dim=1)
        t_dense = _bench_ms(
            lambda: torch.nn.functional.scaled_dot_product_attention(qd, kd, vd, is_causal=True), warmup=2, iters=5
        )
        e2e = t_idx + t_sch + t_att
        print(
            f"{name:27s} | Idx={t_idx:5.2f} | Sch={t_sch:5.3f} | Att={t_att:6.2f} ({tflops:5.1f} TF/s)"
            f" | E2E={e2e:6.2f} vs Dense={t_dense:6.2f} ({t_dense / e2e:4.2f}x E2E / {t_dense / t_att:4.2f}x IndexShare)"
        )
        del q, k, v, qi, kbar, qd, kd, vd, iws, sws, ows
        torch.cuda.empty_cache()


def _run_stage_b_decode(device: torch.device) -> None:
    print("\n=== Stage B Decode: Zero-Schedule GQA-Packed TMA/Gather Decode vs Dense SDPA ===")
    H_q, H_kv, D = 32, 4, 128
    for name, batch, seq_k, B, K in [
        ("Decode_128Kx4_QSA_B16_K256", 4, 131072, 16, 256),
        ("Decode_128Kx4_MSA_B64_K64", 4, 131072, 64, 64),
        ("Decode_256Kx4_QSA_B16_K256", 4, 262144, 16, 256),
        ("Decode_256Kx4_MSA_B64_K128", 4, 262144, 64, 128),
        ("Decode_16Kx128_MSA_B64_K64", 128, 16384, 64, 64),
        ("Decode_16Kx128_QSA_B16_K128", 128, 16384, 16, 128),
    ]:
        T_k = batch * seq_k
        cu_q = tuple(range(batch + 1))
        cu_k = tuple(i * seq_k for i in range(batch + 1))
        off = tuple(seq_k - 1 for _ in range(batch))
        q = torch.randn(batch, H_q, D, dtype=torch.bfloat16, device=device)
        k = torch.randn(T_k, H_kv, D, dtype=torch.bfloat16, device=device)
        v = torch.randn(T_k, H_kv, D, dtype=torch.bfloat16, device=device)
        bids = torch.randint(0, seq_k // B, (batch, K), dtype=torch.int32, device=device)
        ws = KvOuterWorkspace.allocate(max_splits=32, total_queries=batch, num_q_heads=H_q, head_dim=D, device=device)

        t_dec = _bench_ms(
            lambda: sm90_kv_outer_sparse_attn(
                q, k, v, bids, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, block_size=B, q_causal_offsets=off, workspace=ws
            ),
            warmup=5,
            iters=30,
        )
        qd = q.view(batch, 1, H_q, D).transpose(1, 2)
        kd = k.view(batch, seq_k, H_kv, D).transpose(1, 2).repeat_interleave(H_q // H_kv, dim=1)
        vd = v.view(batch, seq_k, H_kv, D).transpose(1, 2).repeat_interleave(H_q // H_kv, dim=1)
        t_dense = _bench_ms(
            lambda: torch.nn.functional.scaled_dot_product_attention(qd, kd, vd, is_causal=False), warmup=3, iters=15
        )
        print(f"{name:27s} | Sparse={t_dec:6.3f} ms vs Dense={t_dense:6.3f} ms ({t_dense / t_dec:5.2f}x)")
        del q, k, v, bids, qd, kd, vd, ws
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-1m", action="store_true", help="Skip the 1M/CP4 Stage A case")
    parser.add_argument("--only", choices=("all", "stage_a", "prefill", "decode"), default="all")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(f"Device: {props.name} (SM {props.major}{props.minor}, {props.multi_processor_count} SMs)")

    if args.only in ("all", "stage_a"):
        _run_stage_a(device, include_1m=not args.skip_1m)
    if args.only in ("all", "prefill"):
        _run_stage_b_prefill(device)
    if args.only in ("all", "decode"):
        _run_stage_b_decode(device)


if __name__ == "__main__":
    main()
