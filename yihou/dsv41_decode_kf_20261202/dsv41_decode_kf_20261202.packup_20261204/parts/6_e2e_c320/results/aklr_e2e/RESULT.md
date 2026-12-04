# AKLR e2e on SGLang 1.0 nightly, DSv4.1-Flash 2P1D p2d4, AgentX c320: RESULT (2026-12-02)

## Headline: D decode (scope per user: decode TPOT of the PD deployment)
Same node (openai smci355-ccs-aus-n06-33, job 37266), same image, same engine/router/client commands, one run each
(n633ab completed its full bench before the stop request arrived):

| D-side metric | AKLR off (n633ab) | AKLR on (n633ak) | delta |
|---|---|---|---|
| TPOT/ITL p50 ms | 9.98 | 9.95 | -0.3% |
| TPOT/ITL p90 ms | 10.89 | 10.68 | -1.9% |
| interactivity p50 | 82.83 | 82.44 | -0.5% |
| D step median ms, all (running mean 25.6 / 25.4) | 33.22 | 33.04 | -0.5% |
| D step median ms, running 17-32 | 33.29 | 33.16 | -0.4% |
| D step median ms, running 33-64 | 37.03 | 36.85 | -0.5% |
| accept len (D logs; simulated 3.51) | 3.509 | 3.511 | - |

The routes that fire on D are compression_metadata, hc_boundary, and hc_boundary_post. wo_a is called on D but falls back.
On P, only a few hc_boundary/_post points are served (19 + 23 distinct points); compression_metadata falls back on P.
Context only: throughput 187,894.8 vs 187,784.2 tok/s/GPU (+0.06%), TTFT p50 1.10 vs 1.02 s.
These are single runs with no replicate, so the run-to-run spread is not measured. None of these deltas is shown to be
real. Cross-node reference: v226nq (crusoe, AKLR off) TPOT p50 9.80 / p90 10.61 ms.

| metric | n633ab AKLR off | n633ak AKLR on | v226nq (crusoe, off) | n33n2 (openai, earlier run, ref) |
|---|---|---|---|---|
| tok/s/GPU | 187,784.18 | 187,894.78 | 187,917.90 | 191,961.67 |
| out tok/s/GPU | 1,410.59 | 1,408.87 | 1,411.08 | 1,437.40 |
| TPOT p50 / p90 ms | 9.98 / 10.89 | 9.95 / 10.68 | 9.80 / 10.61 | 9.23 / 10.31 |
| intvty p50 | 82.83 | 82.44 | 83.39 | 90.06 |
| TTFT p50 / p90 s | 1.02 / 1.70 | 1.10 / 1.85 | 1.08 / 1.89 | 0.77 / 1.44 |
| qps mean | 11.60 | 11.61 | 11.62 | 11.81 |
| OSL mean | 973.5 | 971.8 | 973.5 | 974.4 |
| errors dropped / completed | 3 / 14,253 | 1 / 14,233 | 2 / 14,254 | - |

D decode step time from "Decode batch" lines in the 1200 s profiling window (`scripts/decode_steps.py`; step = running x
accept / gen_tput, an estimate): off median 33.22 ms, on 33.04 ms (-0.5%); by running-req bin 17-32: 33.29 vs 33.16,
33-64: 37.03 vs 36.85. Mean running 25.6 vs 25.4 per rank, accept 3.51 both (SGLANG_SIMULATE_ACC_LEN=3.51).

## Routes that fired (evidence: `[aklr op]` / `[aklr plugin]` lines, AKLR_TRACE=all, results/n633ak/aklr_trace_*.txt)
Plugin load in every engine process: "aklr hooks 5 sglang functions on sglang 1.0.0.dev20261201" (3 admitted by the overlay
+ 2 range-admitted). Per distinct Point (D rank 0 shown; rows = 6 x graph bs):
- `dsv4_compression_metadata` (D): **served** at n_rows 6..768 (every graph bs <= 128 that is a listed workload);
  fallback `no_workload` at 816..1536 (bs 136-256). P: fallback `no_workload` (prefill rows not listed).
- `deepseek_v4_hc_boundary` (D): **served** n_tokens 6-24 (slices160) and 96, 192, 240, 312, 336, 432-768 (slices80);
  fallback `no_workload` at 30-84, 108-180, 264, 288, 360, 384, >=816. `deepseek_v4_hc_boundary_post` (D): **served** 6-768
  (all decode rows), fallback >=816. P: 19 / 23 distinct Points served, thousands fall back (prefill lengths).
- `deepseek_v4_wo_a_mxfp8` (D): route called, **fallback `out_of_contract`** every call (the 1.0 call is not the
  `emit_fp8=True, fp8_grid=False` form the route takes; also its only schema is n_groups4, DPA runs 8 groups).
- `DeepseekV2MoE.forward_normal` (range-admitted, no overlay needed): fallback `out_of_contract` (V4.1 experts/EP).
- `dsa_backend._forward_tilelang` (range-admitted): never called (DSv4 does not use the DSA backend).
Graph decode at c320 runs 1-64 reqs per rank (rows <= 384) almost all the time, i.e. inside the served range for metadata
and hc_boundary_post; hc_boundary (no post) is served only at the listed row counts.

## What blocked each other asset (code read of sglang 5d521f0d2a + probe; details in PLAN.md section 2)
- version gate: all DSv4 SGLang routes are pinned `0.5.23`; image reports `1.0.0.dev20261201`. Worked around for the
  3 portable routes by `AKLR_SGLANG_ADMIT_TARGETS` (aklr_admit_targets.patch, hook.py only).
- `deepseek_v4_router` (select_experts): not portable - 1.0 V4.1 routing passes `sqrtsoftplus_log1p` / packed ids that the
  route ignores; decode goes through the split-K router (`router_logits_partials`), where the route falls back anyway.
- `dsv4_sort_quant` and `dsv4_moe_experts_route`: decline every EP call (`expert_mask` is set for EP>1 with the aiter runner);
  D is EP4, P EP2.
- `dsv4_decode_route` (sparse decode): needs the 584-byte V4 fp8 pool; 1.0 on gfx950 uses KVLayout.V41 and a new
  `compact_attention_hip` path; split tables cover 16/32 heads only (DPA runs 64).
- DSpark step/verify logits routes: target `DsparkDraftSampler._build_megakernel_steps` removed in 1.0.
- aiter-provider ops (fused_moe MXFP4 385/top7, fp8_paged_mqa_logits indexer, sparse MLA, mhc_*): need `aiter.plugin`,
  absent in aiter 581579ab (probe: ModuleNotFoundError).
- DSv4.1 monokernel: 0.5.23 spec, TP-only, <=48 rows, MoRI PD, needs --enable-amd-monokernel.

## Run ids and files
- AKLR on: `s16-n633ak-2p1d4-stickyp2-mr1024-m085d084` (+`-c320`), 08:29Z start, profiling 08:50:12Z+1200 s.
  AKLR off: `s16-n633ab-2p1d4-stickyp2-mr1024-m085d084` (+`-c320`), 09:14Z start, profiling 09:31:15Z+1200 s.
  Both under `/perf_apps/yihou/dsv41_vllm_pd_20261119/runs/`; ledger `/perf_apps/yihou/dsv41_vllm_pd_20261119/results/ledger.csv`.
- Copied here: `results/n633ak/`, `results/n633ab/` (inferencex_result.json, engines/cmd_*.txt, router_cmd.txt,
  benchmark_command.txt, smoke.json, aklr_chat1-3.json, s3.log, d0_decode_batch_every20.txt; AKLR arm also
  aklr_trace_{p0,p1,d0}.txt, engines/aklr_pip_*.log), `results/compare_table.md`, `results/decode_steps.txt`.
- Command equality: engine cmds equal v226nq's except the PID preamble and the AKLR pip prefix; benchmark command and
  router cmd equal between the two arms (and to v226nq except /shared_nfs -> /perf_apps paths).
- Functional check (AKLR on): smoke + 3 chats coherent (17*23 -> "391", Paris/Louvre, a correct Fibonacci function);
  no garble check beyond that (perf phase).
- Kit: `scripts/` (launch_oai_aklr_yihou.sh, go_oai_aklr.sh, s3_pd_2p1d4_8a.sh, s3_pd_lib8a.sh, aklr_check.sh, compare.py,
  decode_steps.py), wheel `wheel/aklr-0.1.dev0+g7ce3f94.yihou-py3-none-any.whl`, `aklr_src/` (clone 7ce3f94 + patch),
  NFS copy `/perf_apps/yihou/dsv41_aklr_e2e_20261202/` (MD5SUMS_staged.txt). Node released 17:55 CST (pool r-1202162014-09f4) per the original brief; the later "hand n06-33 to measure / stop n633ab" messages arrived after the release and after n633ab had finished.

## Not done
- No replicate of either arm (spread unknown). No per-kernel profile of the served routes inside the graph.
- n33n2 is listed only as reference; it ran on another node.
