# Plan: DSv4.1-Flash decode kernels at medium concurrency (SGLang 1.0 nightly PD, MI355X)

Inputs: mission.md; research/decode_op_shapes.md (code read of 5d521f0d2a); research/aklr_report.md (AKLR main 7ce3f94);
baseline v226nq c320 (../dsv41_sglang_pd_20261127/dsv41_sglang_pd_20261127.packup_20261201/results/c320/v226nq);
distributions ../dsv41_sglang_pd_20261127/research/nightly_why/ttft_tput/dist_out.md; prior decode-top4 KF
(../dsv41_kf_20261120/dsv41_kf_20261120.packup_20261201, notes N1-N22).

## 0. Targets and arithmetic
- Baseline c320: TPOT/ITL p50 9.8 ms, DSPARK accept len ~3.51 (D log, running>=20), steady D running/rank p50 29-34.
- Interactivity +50% == ITL x 0.667 at equal acceptance == decode step time -33%. With top-4 at 2x, the top-4 must cover
  >= ~67% of step GPU time (Amdahl). Measure this share first; if it is smaller, report the ceiling before spending GPU hours.

## 1. Shape bins (from code + dist_out.md)
- Rows per op: verify T = 6B, draft T = 5B (B = running requests on the rank). MoE/collectives use Tp = max T over the 4 DP
  ranks (padded to the graph bucket). Graph buckets B: 1-8, 10-32 step 2, 40.
- Batch bins: S = B in [1,20] (T 6..120), M = B in (20,40] (T 126..240; buckets 22..32, 40).
- Context: only the DSA indexer (logits + top-k) depends on L; everything else depends on B only. ISL p50 ~89k, P90 ~300k.
  L bins: L1 = (0, 128k], L2 = (128k, 300k]; above 300k -> original kernel. Also mind the 16,384 switch (filtered verify
  graph, layers 24-36 fixed 16k candidates, layer 20 block scores).
- AKLR dispatch is exact-size: every bucketed T inside the two bins becomes a workload; L is an any_size axis with a cap.

## 2. Measure (step 2 of the mission)
- Port tool2 (per-op) and tool3 (whole DSPARK step) from the 11-11 image to the nightly 1.0 image (5d521f0d2a); parity check
  vs the D server log (step time at the same B) before using numbers.
- Grid: B in {8, 16, 24, 32, 40} x L in {32k, 128k, 300k}, accept 3.51; tool3 for step time + kernel profile, tool2 for
  per-op roll-up and shape export.
- E2E: re-run nightly c320 with the D engine's torch profiler window (steady phase) -> kernel table; map kernels -> ops.
- Cross-validate the three sources: op set, per-op share, shapes (M/N/K, heads, L). Output results/hot_ops.md: top-4 hot ops +
  fusable chains (e.g. mHC+RMSNorm+quant, act-quant into GEMM, router+topk).

## 3. GEMM retune (step 3)
- aiter gemm_a8w8_blockscale (wqkv_a, wq_b, wo_b, shared expert, Engram wkv), wo_a batched, lm_head: tune for exact
  M = 6B / 5B at the graph buckets; A/B with tool3 (same node, same point) and per-op. KB task gemm_retune is the procedure.

## 4. Worksets + KernelForge (step 4)
- One workset per top-4 op from the live shapes (both bins; cold-cache timing - prior lesson N16; full M coverage - N18).
- Consult AKLR kernel-optimization-book pages; seed from AKLR assets that already exist (fp8_paged_mqa_logits indexer,
  sparse FlashMLA, dsv4 router, wo_a mxfp8). Parallel campaigns, one GPU each; crusoe nodes: gpu-burn on idle GPUs.
- Gate: >= 2x per op in its bin; < 1.5x not sent to e2e (11-27 rule). Independent re-measure outside Forge.

## 5. E2E (step 5)
- Integrate as an overlay (dispatch by bin, fallback above P90 / outside bins); same-node A/B at c320, report ITL/TPOT,
  interactivity, tok/s/GPU. Parallel track: teammate aklr-e2e measures the existing AKLR assets on the nightly (aklr_e2e/).

## Team
- leader (main): plan, polls every 20 min, cross-validation, decisions.
- tools: port + run tool2/tool3 on the nightly; e2e-prof: nightly c320 e2e with profiler; watchdog: 10-min checks during runs.
- gemm: retune; kf-1..4: one Forge campaign each (step 4). aklr-e2e: existing AKLR assets e2e (running).

## Machines
- Step 2-3: 1 node (openai preferred) for tools + e2e profile; aklr-e2e holds its own node. Step 4: 1-2 nodes (4 campaigns).
