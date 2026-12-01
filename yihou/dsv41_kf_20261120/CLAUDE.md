# TASK (2026-11-25 16:40Z, plan step E) — KernelForge on the four DSv4.1-Flash decode hot ops

Kernel teammate of the DSv4.1 PD project. Mission (MUST, re-read every 10 min): `mission.md` (this dir).
Assignment from main (infera-dsv41-09, 16:35Z), with the user's standing instruction (11-25 ~15:11Z: after the mHC wrap-up,
wait for e2e and Forge the new hot ops):

1. Build an operator workset (definitions / workloads / correctness / performance / forge task) for the agreed decode top-4
   with the `workset/build/make_workset.py` pattern, from main's spec + call records; validate baselines on GPU.
2. Run KernelForge (agent-sys-kernel-forge skill, AKLR KB mandatory). Main suggests #1 and #3 first (same fused_moe source).
3. Independent re-measure of finals (correctness + kernel-only timing), hand-off to main for the e2e A/B.

| # | operator_id | share of decode step | entry |
|---|---|---|---|
| 1 | moe_stage1_a8w4_decode | ~21% | aiter fused_moe stage 1 (FlyDSL `mfma_moe1_silu_mul_afp8_wfp4_*`), M=2T, E384 top6, w13 [384,2304,2560] fp4x2 |
| 2 | mxfp8_block32_gemm_decode | ~12% | `vllm::rocm_mxfp8_block32_gemm(_quant)`, `rocm_dsv41_mxfp8_wo_a_bmm` (wq_b, wo_b, wo_a, wqkv_a, shared experts) |
| 3 | moe_stage2_a4w4_decode | ~12% | aiter fused_moe stage 2 `gemm2_a4w4_*`, w2 [384,5120,576] fp4x2 |
| 4 | indexer_topk_mxfp4_decode | ~5% | `_pa_mqa_logits_mxfp4_kernel` + `radix_topk_*` (k512/k2048), ctx 173k/192k |

Shape cases per decode rank: T = 1128 / 1338 (primary) / 1368 / 1530 / 1692.

## Key references
- Main's spec: `../dsv41_vllm_pd_20261119/results/stepD_top4_20261125/{REPORT.md,workset_spec.yaml}` (READ-ONLY);
  call records `tool2_shapeA/*/aklr_export/rank*/{calls.*.jsonl,operator_shapes.*.json}`.
- Image `infera-vllm-dsv41:0007cd8087f1-nightly-9c1d45c2` (vllm 0.34.0rc1.dev897+g9c1d45c21, torch 2.13 rocm10,
  triton 3.8, flydsl 0.4.2), on openai n03-33.
- Machines: openai n03-33 (job 36507, until ~02:42Z 11-26) GPUs 0-3 lent by main; GPUs 4-7 after vllm-tool2 ends (main
  tells). More via pool (main: openai preferred; user 11-24: kf prefers crusoe; e2e has machine priority).
- mHC lessons that apply here (notes N3-N13 in `dsv41_kf_20261120.packup_20261125/notes.md`): workset inside the engine
  as `.infera_forge_workset`; time only the kernel (no harness copy in the timed region); bare baseline must equal the
  in-model per-call time; stagger campaign starts; harness entry point must be gate-protected, not only "off-limits" in prose.

## Core principles
- Delete only literal paths containing yihou; no recursive delete with a variable target; kill by PID. Docker only
  (containers `yihou-dsv41kf-*`); files on n03-33 under /data/yihou/dsv41_kf_20261120.
- Suspend, don't conclude: shares cite main's step-D tables; mark [F]/[A]/[I].
- English in files, Chinese to the user. Commits `git commit -s`, only this workspace, never .secrets/.
- Crons: mission 10 min, leader poll 20 min, Forge watchdog 10 min while campaigns run. Ledger: run_start/run_end,
  campaign, kernel records (never `plan`).
- Sub-workspace for this step: `decode_top4/` (research, build, results, debug, scripts).

## Status
- 16:40Z start: read spec; n03-33 reachable, image present, GPUs 0-7 idle at check; yihou-inproc-v2a/b (main's) running.

## Previous phase
mHC seam rounds 1-4 closed 15:58Z (results/r4fin_20261125/SUMMARY.md; hand-off research/mhc_vllm_integration_plan.md).
Old CLAUDE.md: `CLAUDE.mhc.20261125-1640.md.bak`.
- 11-26 03:05Z RESTART on openai n02-21 (job 36943, 8 GPUs, lent by main): n03-33 requeued 18:31Z 11-25 while this session waited ~10 h on an rm permission prompt (incident in ledger). Sources streamed to decode_top4/source (aiter, vllm, flydsl from vllm 9c1d45c2 base; infera image only adds Mooncake-connector patches + router). Building infera-vllm-dsv41:0007cd8087f1 on n02-21 for main (log /data/yihou/dsv41_kf_20261120/logs/build_infera_0007cd808.log; then docker save to /perf_apps/yihou/dsv41_vllm_pd_20261119/images/).
- 11-26 04:03Z Forge campaign moe_experts_a8w4_decode (#1+#3 merged) started on n02-21 GPU0, 8 h (scripts decode_top4/scripts/n02_forge_launch.sh, brief scripts/program_moe_experts_a8w4_decode.md). Workset decode_top4/ws_moe (data on node /data/yihou/dsv41_kf_20261120/work/ws_data/moe): baseline 48.8-49.2 dB vs torch ref (gate 40), graph 0.675-0.754 ms = in-model per call. Watchdog cron 5cff0a5b. Next: worksets #2 mxfp8 GEMM and #4 indexer from the same capture (cap1).
- 11-26 04:13Z Forge campaign 2 mxfp8_block32_gemm_decode started n02-21 GPU1, 8 h. Workset decode_top4/ws_gemm (8 cases S1-S6 at T1338 + S1/S2 at T1692): 55.6 dB vs fp32 torch reference (gate 45; weights un-shuffled from vLLM's in-place (16,16) preshuffle), graph baseline wq_b 0.074, wo_b 0.073, wo_a 0.049, wqkv_a 0.024, shexp w13 0.048 / w2 0.024 ms = tool2 per-call. MoE anchor 0.7023 ms OK. Next: #4 indexer workset (kv cache 2.7 GB random-valid mxfp4, logits [T,524288] fp32, topk output -> compare sorted top-k logit values).
- 11-26 04:20Z Forge campaign 3 indexer_topk_mxfp4_decode started GPU2, 8 h (ws decode_top4/ws_indexer; 143.7 dB vs torch ref; graph 0.587-0.832 ms incl harness gather+sort; tool2 per call ~0.61 -> harness share to measure). GEMM anchor 0.0687 ms vs validation S1 0.074 (check). Capture container stopped.
- 11-26 05:07Z Forge campaign 4 sparse_mla_fp8_decode (step-D reserve op, ~4.3%) started n02-21 GPU3, 8 h. Capture cap3 (kf_capture KF_CAPTURE_ONLY=sparse_mla_fwd, calls 0/3/21) -> ws decode_top4/ws_sparse_mla, 7 cases (c2 x 5 T, c1/c0 @T1338), compacted random-valid fp8 KV pool (one allocation, one scale). Correctness: MXFP8 data-domain SNR 20.6-24.6 dB vs torch ref (dequant domain 29.1 dB, scale bytes 98.4% equal), gate 18. Graph baseline c2 0.092/0.107/0.109/0.118/0.051 (T1692 capture has fewer pages), c1 0.113, c0 0.046 ms = tool2 per call. Anchor 0.0933 (mean of cases; per-case within ~5% of validation).
- 11-26 06:05Z mHC r4 overlay null in main's A/B (shape A T=1344 -> mid2048; forks cover mid256/384) -> bf16_d overlay dropped (notes N14). sparse_mla campaign GPU3 from 05:07Z (fork-built). mxscale tuner GPU5. cap3 stopped. GPU4 free.
- 11-26 ~06:10Z ws_gemm_full (evaluation only, 50 cases: 10 GEMM ops x 5 T; backend switches with M per capture trees) prep/kernels/validation on GPU4. sparse-MLA T1692 case = known capture defect (0.05 ms, page count off): excluded from claims, stays in the sealed campaign.
- 2026-11-26T06:15:38Z sparse_mla campaign relaunched (void first run: Forge default --snr-threshold 30 vs workset gate 18). Status: MoE 6 iters all REVERT_PERF (0.96-0.99x), GEMM 3 iters (1 KEEP 1.008x), indexer 3 iters REVERT_PERF (0.93-1.004x).
- 2026-11-26T07:37:12Z user: emphasize target >= 2x (200%) to the campaigns 'next round if there is a parameter'. Forge has no live steering parameter (program md is snapshotted at fresh launch, immutable on resume); the goal (>=2x on every case, structural changes preferred, say so with arithmetic if a floor makes it impossible) is now in all four briefs (decode_top4/scripts/program_*.md + node forge/prior/) and takes effect on the next fresh campaign.
- 2026-11-26T07:58:00Z main: combined tool-3 A/B/C on n02-21 GPUs 6,7 (A stock, B indexer_de75215+sparse_mla_cf7a767, C=B+moe_488c3ad), ~1.5 h; keep GPUs 6,7 free and overlay dirs unchanged. Future re-measures on GPU 4 only.
- 2026-11-26T10:15Z handed-off overlays: indexer_656b7f4 (1.208x), sparse_mla_dc44081 (1.180x; later 74d89c0 = no gain); MoE 488c3ad dropped by main's A/B. GEMM none (best re-measured 1.022x). Tuner: no gain in 5 rows.
- 2026-11-26T12:27Z ROUND 2 (main OK): n02-21 GPU0 MoE, GPU1 GEMM wq_b family (ws_gemm_wq_b), GPU2 indexer, fresh from stock, >=2x briefs, until ~18:20Z; GPU3 GEMM wo_b family after sparse_mla ends. Round-1 dirs in forge/runs_r1/. Pending: sparse_mla final + smla_check -> main A/B3 (with indexer_4707282).
- 2026-11-26T13:14Z: sparse_mla FINAL aa2a608 (1.19-1.36x, output = stock) + indexer_4707282 in main's A/B3 (ROCR 6,7). GPU3 now GEMM wo_b family (r2). Round 2 on GPUs 0-3 until ~18:20Z; re-measures on GPUs 4-5.
- 2026-11-26T15:00Z: KEPT by main: indexer_4707282 + sparse_mla_aa2a608 (-1.16% step p50). Next hand-offs: indexer r2 final (12a5f06 already 1.298x), GEMM wq_b da32733 optional, campaign finals ~18:00-18:20Z.
- 2026-11-26T15:02Z plan (main): A/B takes ~1 h, job ends ~19:00Z. Send the indexer round-2 best by ~17:00Z if it clearly beats 4707282 (12a5f06 1.298x already does) so one A/B fits; campaign finals (~18:00-18:20Z) go packed (overlay + re-measure + output check) for A/B on the next node. Copy every overlay/log off n02-21 into the packup before ~18:50Z.
- 2026-11-26T18:42Z: FINAL PACKUP done; round 2 closed. No kf containers running on n02-21.
- 2026-11-27T03:12Z: o11y packup relay from main: nothing new since 18:42Z packup; ledger decision kf-n02-21-ended-20261126 (n02-21 job 36943 ended ~19:00Z 11-26). Stale waiter on n02-21 stopped. Idle, waiting for main's next node.
- 2026-11-27T03:40Z: user rule: per-op gain < 1.5x is not sent to e2e A/B; f50972b/38b7969/67d82c2 withdrawn (main acked). Step-E packup completed: README 'Step E summary', overlays/README.md (+ moe_38b7969 tuned-fmoe csv row, unverified in-engine), all 7 worksets (no data) in scripts/kf/decode_top4/ws, REPRODUCE §7. Told main: no GPUs for kf on the crusoe node until new hot ops are named.
- 2026-11-27T03:36Z: PAUSED by the user until further notice; mission/poll crons deleted. Restart only on the user's word.
