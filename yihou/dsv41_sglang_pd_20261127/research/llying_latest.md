# llying's latest DSv4.1-Flash vLLM PD number (lens g) — 2026-11-27

Evidence labels: [FH] = read by me in the cited file / data / command output; [2H] = inferred or arithmetic on FH numbers.
Repo = `/home/yihou/dev/git.16-19/infera.dsv41` (origin `git@github.com:AMD-AGI/Infera.git`), fetched 2026-11-27 ~05:00 UTC.
`LYB` = branch `origin/dev/pd_opt/vllm_dsv41_agentx`, `LY` = `llying/vllm-1p1d-dsv41-crusoe-20261123/` on that branch.
Read with `git show "origin/dev/pd_opt/vllm_dsv41_agentx:llying/vllm-1p1d-dsv41-crusoe-20261123/<file>"` (quote the refspec in zsh).

## 1. Headline

- **llying's best is newer than the 486,737 we used: R14, c704, 503,150 tok/s/GPU (2026-11-25 18:06 UTC)** [FH]
  `LY/README.zh-CN.md:5`, `LY/raw/pd1p1d-c704-r4-hipvmm-1125T1617/summary.txt` (line "AgentX c704 rc=0 in 101 min ... total tok/s/GPU 503,150").
  Arithmetic check [FH data, 2H arithmetic]: `profile_export_aiperf.json` usage_total_tokens 7,305,627,873 / benchmark_duration
  3629.946 s / 4 GPUs = 503,151.
- Same config re-measured on other nodes [FH, `LY/EXPERIMENT.zh-CN.md` R17 block, commit 3fb13e7c0 2026-11-26 07:59]:
  R14 503,150 (v3-006), R15 486,815 (v3-162; its lever did not engage, so = same config), R17-A 491,465 (v3-233, 11-26).
  llying's own statement: mean ~493,800, range ~3.3%, i.e. cross-node single-shot error ~±1.7%; he records R14's +1.8% over R10b
  as "not worse than R10b" and says 503,150 is mainly the result of runs no longer being interrupted
  (`LY/HANDOFF.zh-CN.md` section 9) [FH].
- Progression of his bests [FH, `LY/summary.txt` / README]: crusoe baseline c640 463,531 (11-23) -> R5 a4w4 prefill MoE c640 486,737
  (11-24 02:59) -> R10b c704 494,398 (11-24 23:51, + Engram HIP VMM + router listen backlog 4096) -> R14 c704 503,150 (11-25 18:06,
  + KFD-eviction fixes). Our repro of R5 on v3-033: 489,954 (11-24 18:10) [FH, crusoe
  `/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/summary.log:14`].
- Nothing newer than R14 is recorded as of the branch head `fb00ff0e0` (2026-11-26 10:31 UTC) [FH]. R19 (job 313726, same-node A/B,
  A = R14 config, B = shared-expert stream overlap with high-priority aux stream) was running at that time; its result is **not in git**.
  llying's live work dir (`/home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/logs/summary.log` on crusoe) was not read
  (outside the read permission of this task). Open.
- On 11-26/27 llying's commits moved to GLM-5.2 vLLM PD (`origin/dev/pd_opt/vllm_glm52_agentx`, last commit 8a513463a 11-27 04:17) [FH].
- No llying PR in SemiAnalysisAI/InferenceX for DSv4 (gh search, 15 most recent dsv4 PRs, none by llying) [FH]. His open Infera PRs
  (#246-#251, 11-23) are router/vLLM plumbing (DP engine LB, Mooncake serial legs, arg parser, nofile, idle connections, tokenize
  off event loop) [FH, `gh search prs --repo AMD-AGI/Infera --author llying-001`]; none is cited by the R14 arm.
- agent_sys knowledge base search (`astk.py remote search llying dsv41 vllm pd`) returned only GLM-5.2 SGLang pd_agentx items; no
  DSv4.1 vLLM PD handoff [FH; note: the sync failed, local clone searched as is].
- Crusoe NFS `/shared_nfs/liyingli/` (ls only): `bench_agentx`, `images` (vLLM dsv41 image tar 11-23), `vllm-pd-20261117-runs-archive`
  (11-26), no DSv4.1 1P1D result dir [FH].

## 2. Exact R14 config (vs R4/R5)

Topology and score [FH, `LY/raw/pd1p1d-c704-r4-hipvmm-1125T1617/summary.txt`; flags from R5 `prefill.cmd`/`decode.cmd`, same arm lineage]:

| item | value |
|---|---|
| node / job | crsuse2-m2m-v3-006, job 311936, half-node job (P GPUs 0,1; D GPUs 2,3); co-tenants on the other half (chaojhou 1 GPU, yueyuan 2 GPUs) |
| P | 1 vLLM worker, DP2 x TP1, MoE TP across the 2 DP ranks (AllGather + ReduceScatter, no EP), eager 16,384-token steps, no FULL decode graphs |
| D | 1 vLLM worker, DP2 x TP1, FULL_DECODE_ONLY graphs up to 1728 tokens (288 reqs x 6), prefill-schedule-interval 2, no prefix caching |
| GPUs counted | 4 (P 2 + D 2); P:D = 1:1 |
| concurrency | c704 (R5 was c640) |
| GMU | 0.95 both legs (`arms/r1-capacity.sh`) |
| MoE quant | prefill a4w4 (`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`, `arms/r4-a4w4p.sh`), decode a8w4 default; moe-backend aiter |
| KV | fp8_e4m3, block 128, indexer_kv_dtype mxfp4 + sparse logits; KV tokens/rank P 38,461,927, D 40,743,085 |
| KV transfer | Mooncake (`infera.engine.vllm.gem_mooncake`, canonical_kv, 10 workers, single NIC ionic_2) |
| host KV tier | UMBP standalone (MultiConnector on P), 428,199 MiB pool, here in HIP VMM host memory interleaved over 2 NUMA nodes |
| spec decode | dspark, 5 draft tokens; D synthetic acceptance 3.51; P `rejection_sample_method=block` |
| Engram | cpu_offload, tables in HIP VMM (`VLLM_ROCM_ENGRAM_HIP_VMM=1`, `arms/r4-hipvmm.sh`) |
| router | Infera Rust router, kv-aware, listen backlog raised to 4096 by LD_PRELOAD shim (`instr/listen_backlog.c`) |
| bench | AgentX 3600 s scored window (benchmark_duration 3629.9 s), GATE=0, JIT warm-up before AgentX |

New levers since R4/R5 (all from `LY/HANDOFF.zh-CN.md` sections 4, 8, 9 and `analysis/arm.sh`) [FH]:
1. c704 instead of c640.
2. `VLLM_ROCM_ENGRAM_HIP_VMM=1` on both legs (Engram tables out of KFD userptr).
3. Router listen backlog 4096 (connection resets at the warm-up switch).
4. UMBP pool in HIP VMM host memory with NUMA interleave (`instr/umbp_vmm_pool.so`).
5. THP off in the engines (`instr/thp_off.pth`).
6. vLLM UVA buffers (all_token_ids, 4 GiB) in HIP VMM (`instr/uva_vmm.py`, `VLLM_UVA_VMM=1`).
7. Diagnostics only: hostalloc log preload, per-step recorder, torch profiler at 3300 s.
llying's own reading: items 2-6 are stability fixes that make runs valid, not measured perf levers [FH, HANDOFF section 9].
Levers tested and recorded by him as no gain or not usable: larger KV (hit already at trace limit), EP2 + MegaMoE (P full step +35%),
RCCL channels/protocol, DBO (rejected by vLLM for Engram models), 32k prefill steps (R12, confounded by UMBP outage),
`dp_never_pause` (deadlocked 2/2) [FH, README + HANDOFF section 10]. Shared-expert overlap on P: mechanism shown in a microbenchmark
(~26 ms per 16k step, 74% overlap with RCCL under the high-priority aux stream), end-to-end result pending R19 [FH, HANDOFF 9/10].

## 3. What each stage does per GPU (R14 and our repro)

Sources [FH]: R14 = `LY/raw/pd1p1d-c704-r4-hipvmm-1125T1617/{summary.txt, analysis/steplog.txt, compare-r10b.txt, profile_export_aiperf.json}`
(scored window 17:03 + 3600 s). Repro = crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/{analysis/steplog.txt, analysis/compare.txt, agentx-c640/agentx_conc640_conc640.json}`.

| metric | R14 c704 (503,150) | our repro R5-config c640 (489,954) |
|---|---|---|
| client input tok/s (all 4 GPUs) | 1,997,434 [2H: total_isl 7,250,580,097 / 3629.946] | 1,945,091 [FH json] |
| client output tok/s (all) | 15,165 [2H: 55,047,776 / 3629.946] | 14,725 [FH json] |
| **P computed (uncached) prefill tok/s per P GPU** | 42,865 / 42,822 (rank 0/1) [FH steplog] | 39,190 / 40,199 [FH steplog] |
| P step cadence | mean 332 ms, p50 347 ms; tokens/step mean 14,469, p50 16,384; 3.5 reqs/step | mean 274 ms, p50 314 ms; tokens/step mean 11,171, p50 16,384 |
| P real / dummy steps (3600 s) | 10,665 / 539 (rank 0) | 12,629 / 1,301 |
| P running / waiting per rank (avg) | 3.7-3.8 / 67-72 (p90 ~150) [FH compare] | 3.3-3.4 / 28.5-30.3 (p90 ~75) |
| P GPU KV usage | 3.8-4.1% avg [FH] | 3.3-3.4% |
| P queue time / TTFT (server, mean) | 8.63 s / 9.52 s | 3.67 s / 4.50 s |
| client-visible input per P GPU (incl. cache hits) | ~998.7k tok/s [2H] | ~972.5k tok/s [2H] |
| computed fraction of input | 4.29% -> effective hit ~95.7% [2H: (42,865+42,822)/1,997,434] | 4.08% [2H]; server `prompt_by_source.computed` 279,920,303 / 7.06 G client input = 3.96% [FH json, 2H ratio] |
| prefix-cache hit (bench-reported) | server 0.979, trace theoretical 0.967 [FH summary] | server overall 0.9803 (gpu 0.412 + cpu/external 0.568), theoretical 0.96667 [FH json] |
| **D output tok/s per D GPU** | ~7,582 [2H: 15,165 / 2] | ~7,362 [2H: 14,725 / 2] |
| D query tok/s per rank (1+5 drafts per req) | 13,307 / 13,268 [FH steplog] | 12,898 / 12,863 |
| D steps/s per rank, cadence | 11.96, mean 83.8 ms (p50 90.0, p90 107.4) | 11.49, mean 87.3 ms |
| D decode-only step time model | dt = 21.1 ms + 0.335 ms x reqs (mean reqs 180, mean dt 81.5 ms) [FH] | dt = 19.6 ms + 0.359 ms x reqs (mean reqs 180, mean dt 84.1 ms) |
| **D running reqs per rank** | avg 203.9 / 203.4, p50 215/214, p90 263 [FH compare] | avg 208.6 / 208.1, p50 225, p90 254 [FH compare]; local steplog: time-weighted mean 210, p50 219 [FH `results/llying_repro_steplog_20261124/decode_shape_summary.json`] |
| D waiting per rank | avg 3.75-3.78 | avg 3.76-3.79 |
| D GPU KV usage | avg 0.58, p90 0.75-0.76 | avg 0.59-0.60, p90 0.72 |
| D FULL-graph coverage | 99% of real steps [FH] | ~100% |
| client ITL p50 / TTFT p50 | 27.6 ms / 8.21 s | 29.1 ms / 3.21 s |
| P:D GPU ratio | 1:1 (2:2) | 1:1 (2:2) |

P GPU-time composition (profile at 3300 s) [FH, `LY/EXPERIMENT.zh-CN.md` 5.3 and R14 block]: R1 c768 profile: RCCL comm 32% / 38%
(rank 0/1), MoE GEMM 26%, other 17%, dense GEMM 8%, indexer logits 3-6%, sparse MLA 5%; "GPU 100% busy, sum of categories =
busy time, i.e. no overlap". R14 P profile rank 0 (5.38 s): comm 2,281 ms = 42%, routed MoE a4w4 GEMM ~830 ms, sparse MLA 256 ms,
shared expert ~250 ms = 4.7%. Two P GPUs have a single xGMI link; all-gather/reduce-scatter of a 168 MB step message measured at
53.9 / 52.9 GB/s per direction (`raw/rccl-bench-307619/`).

llying's bottleneck statement [FH, README "瓶颈"; HANDOFF section 4]: at c640-c768 the P2D2 rate is set by P's compute
(P always in full 16k steps, P queue holds most of TTFT), D "has headroom". This is his reading from steplog/queue data; the data
rows above (P waiting ~70/rank vs D waiting ~3.8/rank; P computed tok/s flat at ~40-43k/GPU) are FH, the causal attribution is his.

## 4. Numbers relevant to the SGLang PD comparison [2H]

- Target to match: 503,150 (llying single best) or ~493,800 (his 3-node mean of the same config). Our repro 489,954 is c640 / R5 config.
- Per-GPU decomposition at R14: each P GPU computes ~42.8k uncached prompt tok/s while ~95.7% of input is served from GPU prefix
  cache + UMBP; each D GPU emits ~7.6k output tok/s with ~204 running reqs/rank and 6 query tokens/req.
- AgentX total tok/s is ~99.2% input tokens (1,997,434 of 2,012,599 tok/s), so the score is proportional to input tokens admitted per
  second; input admission is bounded by computed-prefill rate / (1 - hit) [2H arithmetic from the table, not a measured model].

## 5. Open questions (with the measurement that answers them)

1. R19 result (job 313726, v3-173, A = R14 config, B = shared-expert overlap + AUX_PRIO): read llying's live
   `logs/summary.log` / `logs/job-313726.out` (needs his permission or a newer push to `dev/pd_opt/vllm_dsv41_agentx`).
2. Whether 503,150 is reproducible by us: run R14's arm (`arms/r4-hipvmm.sh` + `pipeline11.sh` fixes) at c704 on our node;
   llying's own spread for this config is 486,815-503,150 across 3 nodes.
3. Whether c704 is the peak for R14's config: llying lists "concurrency sweep" as not yet done on a fixed node (HANDOFF section 9).
4. Decode DP2 deadlock (6 occurrences, all in AgentX warm-up with max_tokens=1) is unresolved; it costs a redeploy, not score
   (HANDOFF section 10).
