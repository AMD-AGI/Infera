# InferenceX: SGLang (and reference vLLM) DeepSeek-V4.1-Flash AgentX entries, PD recipes, CI metrics

Written 2026-11-27 (lens e+c). Research only: no GPU jobs, no docker. Evidence tags: [FH] first-hand
(I read the file / API row / PR body / artefact JSON at the given pointer); [2H] second-hand (a PR
author's local, non-CI claim quoted from a PR body, or a previous note of ours not re-checked).
PR bodies are first-hand *as text*, but numbers inside them that were measured locally by the PR author
are [2H] as measurements; CI artefact JSONs and API rows are [FH].

Sources (all under `/home/yihou/dev/git.16-19/infera.dsv41/yihou/`):
- `dsv41_sglang_pd_20261127/debug/ix/bench_20261127.json` = `GET /api/v1/benchmarks?model=DeepSeek-V4.1-Flash&sequence=agentic-traces`
  pulled 2026-11-27 04:29Z; flattened in `debug/ix/table_20261127.txt` (244 rows) and `debug/ix/key_rows_20261127.txt`.
- `dsv41_sglang_pd_20261127/debug/ix/IX` = InferenceX clone at `921949e3c` (2026-11-26 15:47 -0800).
- `dsv41_sglang_pd_20261127/debug/ix/prs/pr_<n>.json` = `gh pr view` dumps (body, comments, files) pulled 2026-11-27.
- `dsv41_sglang_pd_20261127/debug/ix/gb300sgl/a<artifact>/*.json` = CI result JSONs of the GB300 Dynamo-SGLang PD sweep (run 43029773811).
- `dsv41_vllm_pd_20261119/notes/ix/pr5034/art/14426400898/x/*.json` = CI result JSON of #5034 TP4 DPA4 EP4 c256 (run 44231353783).
- Summariser: `dsv41_sglang_pd_20261127/debug/ixscripts/bmk_summary.py`.
- Previous state (11-19): `dsv41_vllm_pd_20261119/research/inferencex.md`.

Repo: `SemiAnalysisAI/InferenceX`. Metric `tput_per_gpu` = (all input tokens incl. prefix-cache hits + output) /
duration / (P GPUs + D GPUs) [FH per `dsv41_vllm_pd_20261119/research/inferencex.md` section 0, which cites
`infx/results/agentic/request_metrics.py:250`].

---

## 0. Decision-relevant summary

1. **No DeepSeek-V4.1-Flash SGLang PD entry on MI355X exists in InferenceX** - not published, not in an open
   or closed PR (gh search over all states, terms dsv41/dsv41flash/DeepSeek-V4.1/MI355X/disagg/mori, 2026-11-27)
   [FH section 5]. The only MI355X DSv4.1-Flash PD row is still TileRT c1 (2,829) [FH API 11-27].
   The current IX tree has no `dsv41flash/sglang/mi355x*` multi-node recipe; the older DeepSeek-V4-Pro MI355X
   SGLang PD recipe (#2823/#3664/#4186, MoRI+UMBP) is no longer in the tree at `921949e3c` [FH `ls
   benchmarks/multi_node/srt-slurm-recipes/` has no `dsv4` dir].
2. **Best MI355X SGLang (colocated)**: published 181,052 (TP2 DPA c64, #5029) [FH API row 448180]; CI of open
   #5034: **249,096** (TP4 DPA4 EP4 c256, run 44231353783) [FH artefact JSON]. #5034 is still OPEN on 11-27
   (last comment 11-21: cookbook sglang#52053 pending; shared-expert-fusion precision question open) [FH pr_5034.json].
3. **Best MI355X vLLM**: published 427,794 (TP1xDP2 + UMBP c384, 2 GPUs, 11-21, #5151) [FH API row 448422];
   **unpublished CI of open #5195: DEP8 (TP1xDP8+EP8, 8 GPUs, vllm-router) c1024 = 515,633 tok/s/GPU,
   p90 intvty 32.7; c512 353,736 @ 101.8; c256 206,961 @ 200.2** (run 45218564620, image
   `vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616`) [FH artefact JSONs]. #5195 was REJECTED by the
   code-owner bot on 11-25 (sweep predates a merged launch-path change, non-main vLLM branch, LD_PRELOAD shim)
   [FH pr_5195.json comments]. 515,633 is above llying's vLLM PD 486,737 [our number; not re-verified here].
4. **Best SGLang PD anywhere: GB300 Dynamo-SGLang 9xDEP2 prefill + 1xDEP16 decode, c7480, 34 GPUs:
   1,071,944 tok/s/GPU @ p90 intvty 105.6** (#4997, run 43029773811) [FH artefact JSON]. Since 11-20 the GB300
   top is Dynamo-vLLM 7xDEP2 + DEP16 c6600, 1,165,602 [FH API table_20261127].
5. What every NVIDIA SGLang PD point does that our PD-A (1x DP4 P + 1x DP4 D, c256) does not [FH recipe
   `disagg-dep16-hicache-variants.yaml` vs `scripts/sgl/s3_pd_lib.sh`, `s3_pd_a_p4d4.sh`]:
   - many small prefill workers (DEP2 each); P:D GPUs 18:16 and 14:16 at the two throughput points (12:32 at the
     interactivity-oriented DEP32 point); ours 4:4;
   - one wide decode DP/EP group (DEP16 or DEP32) with EPLB redundant experts;
   - concurrency 3018-7480, i.e. 69-220 sessions per GPU (ours: 32 per GPU);
   - prefill host-DRAM HiCache tier (ratio 1.2, write_back, direct IO); 15.5% of prompt tokens served from host at c7480;
   - KV-aware prefill routing with 14400 s session affinity (Dynamo), decode round robin + SGLang DP balancing;
   - stream-interval 32 on both roles; SWA prefix tails 2048 with encoder+decoder bounded replay;
   - Mooncake RDMA transfer (not MoRI).
   Which of these matter on MI355X is not measured; see section 7.
6. The only published MI355X SGLang PD AgentX number for any DeepSeek-V4 model is DeepSeek-V4-**Pro** MoRI-SGLang
   1P(TP8 DPA EP8) + 1D(TP8 DPA), c512: 79,806 tok/s/GPU @ p90 60.6, vs colocated SGLang TP8 DPA EP8 c384
   82,903 @ 18.3 (10-28/10-29) [FH API rows 446791, 446922; section 5].
7. In the CI JSONs, Dynamo-SGLang PD and vLLM server-side prompt counters are 2.00x the client input total
   (SGLang colocated: 1.00x) [FH section 3]; server "computed tokens" are not comparable across stacks.

---

## 1. Published leaderboard, best point per (hardware, framework), API pull 2026-11-27 04:29Z

[FH `debug/ix/table_20261127.txt`, max `tput_per_gpu` per hw|framework|disagg; columns: GPUs, conc, tok/s/GPU,
output tok/s/GPU, p90 interactivity, TTFT p50/p90 s, date, IX config id]

| HW | Framework | PD | Topology | GPUs | Conc | tok/s/GPU | out/GPU | p90 intvty | TTFT p50/p90 | Date |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| vr200 | dynamo-vllm | Y | P8x(TP2 DEP2) D1x(DEP16) | 32 | 15800 | 2,993,171 | 42,432 | 180.8 | 1.8/3.8 | 11-13 |
| gb300 | dynamo-vllm | Y | P7x(DEP2) D1x(DEP16) | 30 | 6600 | 1,165,602 | 15,785 | 141.8 | 2.7/9.8 | 11-20 |
| gb300 | **dynamo-sglang** | Y | P9x(DEP2) D1x(DEP16) | 34 | 7480 | **1,071,944** | 16,686 | 105.6 | 4.2/12.3 | 11-13 |
| gb300 | vllm | N | TP4 DEP4 | 4 | 1024 | 863,068 | 6,464 | 26.1 | 3.6/7.3 | 11-10 |
| b300 | dynamo-vllm | Y | P5x(DEP2) D1x(DEP8) | 18 | 3584 | 828,209 | 13,909 | 83.8 | 8.2/13.2 | 11-17 |
| gb200 | dynamo-vllm | Y | P5x(DEP4) D1x(DEP16) | 36 | 5600 | 817,333 | 13,354 | 125.6 | 3.0/6.9 | 11-13 |
| b300 | vllm | N | DEP8 | 8 | 1280 | 625,966 | 4,691 | 35.9 | 3.6/7.1 | 11-10 |
| gb300 | tilert | Y | P6x(DEP2) D1x(DEP32) | 44 | 3200 | 522,354 | 4,935 | 425.5 | 0.6/1.4 | 11-24 |
| b300 | **sglang** | N | TP2 DEP2 DPA, HiCache DRAM | 2 | 256 | **503,971** | 3,690 | 65.9 | 1.0/2.1 | 11-11 |
| mi355x | vllm | N | TP1xDP2 attn, UMBP | 2 | 384 | 427,794 | 3,375 | 15.8 | 1.6/3.7 | 11-21 |
| mi355x | atom | N | TP2 DEP2 DPA | 2 | 256 | 389,350 | 2,885 | 37.8 | 5.8/19.2 | 11-13 |
| b200 | vllm | N | DEP8 | 8 | 576 | 388,471 | 2,800 | 106.7 | 2.5/4.5 | 11-05 |
| gb200 | vllm | N | DEP4 | 4 | 256 | 379,188 | 2,654 | 121.8 | 1.7/3.4 | 11-21 |
| b200 | **sglang** | N | TP4 DEP4 DPA, HiCache DRAM | 4 | 256 | **364,592** | 2,553 | 110.4 | 0.9/1.5 | 11-09 |
| gb200 | **sglang** | N | TP4 DEP4 DPA, HiCache DRAM | 4 | 256 | **355,296** | 2,498 | 108.6 | 0.9/1.6 | 11-06 |
| gb300 | **sglang** | N | TP2 DEP2 DPA | 2 | 160 | **340,890** | 2,671 | 75.8 | 0.6/2.3 | 11-03 |
| mi355x | **sglang** | N | TP2 DP2-attn EP1 | 2 | 64 | **181,052** | 1,319 | 73.3 | 0.8/2.4 | 11-17 |
| mi355x | tilert | Y | P1x TP4 + D1x TP8 | 12 | 1 | 2,829 | 27 | 1333.3 | 0.3/0.5 | 11-07 |

Unpublished but CI-measured (artefact JSONs, section 3): MI355X SGLang TP4 DPA4 EP4 c256 249,096 (#5034);
MI355X vLLM DEP8 c1024 515,633 (#5195). Changes since the 11-19 snapshot [FH diff vs
`dsv41_vllm_pd_20261119/research/inferencex.md` section 1]: MI355X vLLM curve rerun on 11-21 (#5151,
427,451 -> 427,794, image `nightly-9c1d45c2`); GB300 Dynamo-vLLM 1,011,514 -> 1,165,602 (11-20); GB300 TileRT PD
DEP32 points added (11-24, #5094). No SGLang row on any hardware changed after 11-17.

---

## 2. Every DSv4.1-Flash SGLang entry with throughput relevance (published, CI, open PR)

Spec decode on all rows: DSpark, block 5 (5 draft tokens), synthetic acceptance 3.51 (golden AL) [FH API
`spec` column; SGLang env `SGLANG_SIMULATE_ACC_LEN=3.51` in MI355X recipes]. KV dtype on MI355X SGLang:
fp8_e4m3 [FH `notes/ix/pr5034/server_args_tp4dpa_ep4_c256.txt` `kv_cache_dtype`].

| Source | Date | HW | Topology | GPUs | Conc | tok/s/GPU | p90 intvty | Image / sglang | Transfer | Key flags |
|---|---|---|---|---:|---:|---:|---:|---|---|---|
| #4997 merged, run 43029773811 [FH JSON] | 11-13 | GB300 | P 9xDEP2 + D 1xDEP16 | 34 | 7480 | 1,071,944 | 106.6 | `lmsysorg/sglang:nightly-dev-cu13-20261111-314bce7c`, sglang g314bce7cf, Dynamo 1.7.0.dev20261110 | Mooncake RDMA (MNNVL) | D MRR 3072 (192/rank), graph bs 192, `total_requests` |
| same | 11-13 | GB300 | P 7xDEP2 + D 1xDEP16 | 30 | 5540 | 992,956 | 164.3 | same | same | D MRR 1536 (96/rank), graph bs 96, `total_tokens` |
| same | 11-13 | GB300 | P 6xDEP2 + D 1xDEP32 | 44 | 3018 | 474,138 | 328.9 | same | same | D MRR 576 (18/rank), graph bs 18, 32 redundant experts, blockwise rejection |
| #4673 merged (local 3600 s) [2H PR body] | 10-30 | GB300 | P 9xDEP2 + D DEP16, BS 192 | 34 | 7480 | 1,117,063 (local) | 97.4 | `nightly-dev-cu13-20261030-302b78cc` | Mooncake | first prefill-HiCache tuning round |
| #4997 merged, agg | 11-13 | GB300 | TP4 (megakernel c1) | 4 | 1/4/16 | 8,246 / 10,319 / 29,254 | 943 / 571 / 424 | `nightly-dev-cu13-20261030-302b78cc` | - | |
| #5065 open [2H body] | 11-13 | GB300 | TP4 megakernel batch <= 8 | 4 | 4/8/32 | 11,230 / 18,034 / 63,222 (local) | 794 / 758 / 437 | same | - | "a turn takes ~1.6 s of a ~17 s lane cycle" |
| API row (#4900) [FH] | 11-11 | B300 | TP2 DEP2 DPA, HiCache ratio 4 | 2 | 256 | 503,971 | 65.9 | `nightly-dev-cu13-20261107-e45e1d0c` | - | megamoe, flashinfer_mxfp4, consistent_hashing router, chunk 32768, MRR 256 |
| API row [FH] | 11-09 | B200 | TP4 DEP4 DPA, HiCache | 4 | 256 | 364,592 | 110.4 | `nightly-dev-cu13-20261107-e45e1d0c` | - | |
| API row [FH] | 11-06 | GB200 | TP4 DEP4 DPA, HiCache | 4 | 256 | 355,296 | 108.6 | `nightly-dev-cu13-20261027-5884e4fe` | - | |
| API row [FH] | 11-03 | GB300 | TP2 DEP2 DPA | 2 | 160 | 340,890 | 75.8 | `nightly-dev-cu13-20261030-302b78cc` | - | |
| **#5034 open, run 44231353783 [FH JSON]** | 11-18 | **MI355X** | TP4 DPA4 EP4 | 4 | 256 | **249,096** | 77.4 | `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` (sglang 6be0d75ae) | - | interval 40, chunk 65536, MRR 256, graph bs 128, prefill-delayer low watermark 0.85, swa tails 12288, SPF, `ENGRAM_HOST_TABLE_LAYOUT=shared`, `SGLANG_DP_SHARED_EXPERT_LOCAL=1` |
| #5034 same run [2H body table] | 11-18 | MI355X | TP2 DPA c128 / TP2 DPA EP2 c128 / TP4 DPA EP4 c128 | 2/2/4 | 128 | 231,002 / 207,331 / 159,880 | 58.5 / 64.8 / 100.7 | same | - | |
| API row (#5029 merged) [FH] | 11-17 | MI355X | TP2 DP2-attn | 2 | 64 | 181,052 | 73.3 | same image | - | published top |
| #4328 closed (WIP) [FH] | 10-19 | B200 | Dynamo-SGLang 2P1D | - | - | no numbers in body | - | `nightly-dev-20260928-81f27fb3` | - | never merged |

Not SGLang but MI355X SGLang-PD-relevant (other models, open): #5024 GLM-5.2 MI355X SGLang 1P1D over MoRI
(TP1xPP4 prefill + TP4 DPA4 decode at c32-c96; sglang-router consistent hashing + DP-aware) [FH pr_5024.json];
#5138 (llying) GLM-5.2 MI355X `infera-sglang` PD behind the Infera KV-aware router, Mooncake; 2P1D dropped
because the decode node's ionic NICs ran out of firmware table entries with Mooncake native notifications
(`MC_RDMA_NOTIFY_ENABLED=0` fixes it on AUS) [FH pr_5138.json body]; Kimi-K3.1 MI355X SGLang PD recipe in tree
(1P1D TP8/TP8, Mooncake, `disaggregation-ib-device '@fabric.rdma-devices'`, prefill HiCache ratio 4)
[FH `IX/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/sglang/mi355x-fp4/agentx/disagg-variants.yaml:40-149`].

---

## 3. CI artefact metrics (detailed), best runs

Extracted with `debug/ixscripts/bmk_summary.py` and `derived.py` from the CI result JSONs (each JSON is the
`bmk_agentic_*` artefact of the run; 3600 s profile window, warmup dropped). Paths:
GB300 `debug/ix/gb300sgl/a{13901212119,13890961339,13889879513}/*.json`; #5034
`dsv41_vllm_pd_20261119/notes/ix/pr5034/art/14426400898/x/*.json`; vLLM `debug/ix/vllm_art/a{14650558939,
14652075715,14886226898,14886107549,14887155340}/*.json`. All [FH].

| Run | GPUs (P/D) | Conc | Sess/GPU | tok/s/GPU | Out tok/s/GPU | TTFT p50/p90/p95 s | ITL p50/p90 ms | intvty p50/p90 | Input mean / p50 / p90 tok | Out mean / p50 | req/s | GPU hit / CPU hit / overall | KV GPU usage |
|---|---|---:|---:|---:|---:|---|---|---|---|---|---:|---|---:|
| GB300 SGL PD 9P(DEP2)+DEP16 | 34 (18/16) | 7480 | 220 | 1,071,944 | 7,852 | 4.24/12.31/15.63 | 8.2/9.4 | 122.3/106.6 | 138,868 / 97,683 / 297,423 | 1,025 / 431 | 260.5 | 0.806/0.155/0.962 | 0.68 |
| GB300 SGL PD 7P(DEP2)+DEP16 | 30 (14/16) | 5540 | 185 | 992,956 | 7,205 | 3.82/11.12/14.21 | 5.7/6.1 | 174.7/164.3 | 141,314 / 99,992 / 303,980 | 1,033 / 434 | 209.3 | 0.835/0.128/0.964 | 0.39 |
| GB300 SGL PD 6P(DEP2)+DEP32 | 44 (12/32) | 3018 | 69 | 474,138 | 3,268 | 0.69/2.35/3.91 | 2.8/3.0 | 355.8/328.9 | 149,369 / 105,330 / 328,333 | 1,037 / 431 | 138.7 | 0.909/0.060/0.969 | 0.15 |
| MI355X SGL #5034 TP4 DPA4 EP4 | 4 | 256 | 64 | 249,096 | 1,774 | 1.55/3.57/11.19 | 11.8/12.9 | 84.7/77.4 | 135,700 / 103,053 / 265,590 | 973 / 396 | 7.29 | 0.964/-/0.964 | 0.35 |
| MI355X vLLM DP2+UMBP (#5151) | 2 | 384 | 192 | 427,794 | 3,375 | 1.59/3.69/5.05 | 49.2/63.3 | 20.3/15.8 | 113,903 / 77,059 / 248,477 | 906 / 406 | 7.45 | 0.901/0.059/0.960 | 0.79 |
| MI355X vLLM DP2+UMBP (#5151) | 2 | 256 | 128 | 408,873 | 2,998 | 1.02/2.45/3.41 | 28.1/40.7 | 35.6/24.6 | 128,979 / 92,332 / 269,041 | 953 / 395 | 6.30 | 0.958/0.006/0.964 | 0.54 |
| MI355X vLLM DEP8 (#5195, unpublished) | 8 | 1024 | 128 | 515,633 | 3,829 | 2.59/5.64/6.54 | 17.4/30.6 | 57.3/32.7 | 132,206 / 93,538 / 280,742 | 989 / 420 | 30.97 | 0.959/0/0.959 | 0.43 |
| MI355X vLLM DEP8 (#5195, unpublished) | 8 | 512 | 64 | 353,736 | 2,598 | 1.93/5.06/6.06 | 6.1/9.8 | 163.8/101.8 | 139,432 / 99,377 / 296,376 | 1,031 / 436 | 20.15 | 0.962/0/0.962 | 0.18 |
| MI355X vLLM DEP8 (#5195, unpublished) | 8 | 256 | 32 | 206,961 | 1,423 | 1.49/3.38/5.20 | 4.3/5.0 | 235.5/200.2 | 147,438 / 104,474 / 317,782 | 1,020 / 425 | 11.16 | 0.965/0/0.965 | 0.12 |

PD per-role rates (client tokens; derived = client tok/s / role GPUs) [FH `derived.py` output]:

| Run | Input tok/s per P GPU (incl. cache hits) | Output tok/s per D GPU | Sessions per D rank | Decode running cap per rank |
|---|---:|---:|---:|---:|
| GB300 9P+DEP16 c7480 | 2,009,950 | 16,686 | 468 | 192 |
| GB300 7P+DEP16 c5540 | 2,112,322 | 13,510 | 346 | 96 |
| GB300 6P+DEP32 c3018 | 1,726,524 | 4,493 | 94 | 18 |
| Our PD-A c256 FAST-1200 (4P/4D) [2H, from the task context; not re-read] | ~273,700 (136,868 x 8 / 4) | n/a here | 64 | 64 (MRR 256 / 4) at launch default |

Caveats [FH]:
- Server-side counters (`server_metrics.tokens.prompt_total`, `prompt_by_source.computed`) equal 2.00x the client
  input total for every Dynamo-SGLang PD and vLLM JSON above, and 1.00x for the SGLang colocated #5034 JSON
  (`derived.py` column `srv_prompt/client_in`). So the server "computed tokens" counts cannot be compared across
  frameworks or converted to per-GPU prefill rates without knowing what is double-counted. Ratios from the same
  counter set: computed fraction 1.96% (GB300 c7480), 1.86% (c5540), 1.58% (c3018), 3.66% (#5034 c256),
  4.02% (vLLM c384), 4.11% (vLLM DEP8 c1024). Whether the 2x comes from the decode role re-reporting prompt
  tokens is not verified (open question Q3).
- GB300 power: prefill 1,085 W avg, decode 1,230 W avg per GPU at c7480; MI355X #5034 877 W avg [FH JSON].

---

## 4. The GB300 Dynamo-SGLang PD recipe in full (what it sets)

File: `debug/ix/IX/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/dsv41flash/sglang/gb300-fp4/agentx/disagg-dep16-hicache-variants.yaml`
(251 lines, at IX `921949e3c`) [FH, line refs below].

Frontend (Dynamo 1.7.0.dev20261110) [FH :44-62]: `router-mode kv`, `router-session-affinity-ttl-secs 14400`,
active-decode/prefill thresholds None, `DYN_ROUTER_TEMPERATURE 0`, fastokens tokenizer with 8 GB cache,
`DYN_TCP_CHANNEL_BUFFER 128`. Benchmark client sets `X-Dynamo-Session-Id` from the correlation id [FH :230-236].

Prefill role (per worker = 2 GPUs; base `nodes: 5` = 9 workers on 4-GPU nodes at c7480, 4 nodes = 7 at c5540,
3 nodes = 6 at c3018) [FH :63-140, overrides :238-251]:
- `tensor-parallel-size 2`, `data-parallel-size 2`, `expert-parallel-size 2`, `enable-dp-attention`,
  `enable-dp-lm-head`, `enable-dp-attention-local-control-broadcast`, `moe-a2a-backend megamoe`,
  `dsv4-attn-backend flashmla_mega`.
- `chunked-prefill-size 65536`, `max-prefill-tokens 32768`, `max-running-requests 128` ("64 per DP rank, as
  vLLM's prefill max-num-seqs; absorbs the client's turn burst"), `stream-interval 32`.
- `swa-prefix-tails 2048`, `enable-decoder-swa-bounded-replay`, `enable-encoder-swa-bounded-replay`.
- HiCache: `enable-hierarchical-cache`, `hicache-ratio 1.2`, `hicache-mem-layout page_first_direct`,
  `hicache-io-backend direct`, `hicache-write-policy write_back`, `mem-fraction-static 0.85`.
- Env: `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` + layout `per_rank`, `SGLANG_DSV4_KV_LAYOUT=v41_new`,
  `SGLANG_ENABLE_PREFILL_WAR_READ_DONE=1`, `SGLANG_MOONCAKE_CUSTOM_MEM_POOL=True`,
  `SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=65536`, `SGLANG_OPT_DSV41_BF16_INDEX_LOGITS=1`,
  `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=1`, Mooncake `MOONCAKE_PROTOCOL=rdma`, `MC_FORCE_MNNVL=1`,
  `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, Dynamo admission limits 10000.
- `kv_events: true` (feeds the KV router).

Decode role (1 worker, 16 GPUs = 4 nodes; DEP32 = 8 nodes at c3018) [FH :141-224]:
- `tensor-parallel-size 16`, `data-parallel-size 16`, `expert-parallel-size 16`, DP attention + DP LM head +
  local control broadcast, `enable-fp32-lm-head`, megamoe, flashmla_mega.
- `router-mode round-robin`, `load-balance-method total_tokens` (c5540) / `total_requests` (c7480, c3018).
- `disaggregation-decode-extra-slots 256` (80 at DEP32), `stream-interval 32`, `swa-prefix-tails 2048`,
  decoder bounded replay, `mem-fraction-static 0.75`.
- `enable-eplb`, `ep-num-redundant-experts 16` (32 at DEP32), `eplb-rebalance-num-iterations 15000`.
- Per point: `max-running-requests` 3072 / 1536 / 576 and `cuda-graph-max-bs-decode` 192 / 96 / 18.
- Env: `SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS=1`, `DYN_SGL_GATEWAY_WORKERS=16` ("One gateway process saturates a
  CPU core serving 16 DP ranks"), `SGLANG_OPT_DEEPGEMM_MEGA_GATE=1`, MEGA_MOE max tokens/rank 16384,
  `SGLANG_OPT_DSV41_BLOCKWISE_REJECTION=1` at DEP32 only; `kv_events: false`.
- Spec: `speculative-algorithm DSPARK`, `speculative-dspark-block-size 5`, `speculative-num-steps 5` on both roles.

Author-stated rationale (PR bodies; their local measurements = [2H]):
- #4595 (10-28): prefill uses a local host-DRAM HiCache tier instead of the Mooncake external linker because with
  the linker "an L3 hit is read layer by layer at forward time with one blocking get per layer"; at c7480 the
  client's turn burst in minutes 6-8 builds deep prefill queues, device-radix prefixes age out and "prefill stalls
  (inter-batch gaps were about 40% of wall time)"; with the host tier "prompt hit rate reaches 0.966 (theoretical
  0.971)". Decode `disaggregation-decode-polling-interval` back to default 1 because at 8 "each admission batch
  stalled the decode loop about 2 ms". Decode mem-fraction 0.85 OOMed at CUDA-graph capture; 0.75 works.
- #4673 (10-30): "Prefill stays saturated at every point. Concurrency is sized so prefill always has queued work;
  the decode batch is whatever the prefill rate supports (Little's law)". "Binding decode cap (c5540)... the extra
  requests wait for admission instead of widening every decode step." "`total_requests` keeps the per-rank running
  counts within 2-7 of each other (11-26 with `total_tokens`)".
- #4997 (11-13): DEP32 "keeps each rank at about 18 running requests, so the decode step stays short"; stream
  interval 32 added on the prefill role "a prefill worker streams only the first token, so the change to 32 does
  not affect it".
- #4303 (10-19, superseded): before HiCache they used Mooncake external linking (80 GB prefill / 140 GB decode
  global segments), prefill KV routing with 14400 s TTL, decode round robin + `total_tokens`.

---

## 5. PR inventory (gh search, all states, pulled 2026-11-27)

Search: `gh pr list -R SemiAnalysisAI/InferenceX --state all --search <q>` for q in {"sglang dsv41 OR dsv41flash
sglang OR dsv4 sglang", "created:>=2026-11-15 DSV4.1|dsv41flash|DeepSeek-V4.1|MI355X|dsv4", "disagg MI355X sglang",
"mori sglang"}; raw list `/home/yihou/.claude/projects/-home-yihou-dev-git-16-19-infera-dsv41/7849b4d4-4426-4249-a296-715632164df7/tool-results/bk3tig6w8.txt`
(session scratch) and bodies in `debug/ix/prs/` [FH].

DSv4.1-Flash SGLang, MI355X:
| PR | State | Dates | Content |
|---|---|---|---|
| #3245 | closed | 09-18 | first MI355X DSv4.1 SGLang DSpark AgentX (Klaud Cold) |
| #3343 | merged | 09-21..09-24 | "Improve DeepSeek V4.1 Flash performance" (MI355X SGLang) |
| #3696, #3926, #4050, #4367 | merged | 10-03..10-22 | AMD (1am9trash) image bumps of the MI355X SGLang MTP agentic curve |
| #4238 | closed | 10-17 | superseded image bump |
| #5029 | merged | 11-12..11-17 | image `v0.5.23-rocm10-mi35x-20261111`; current published curve (181,052 top) |
| #5034 | **open** | 11-12.. | caps, fastokens, DPA c128/c256, TP4 DPA4 EP4 c256 249,096 (CI run 44231353783); cookbook sglang#50677 merged, #52053 pending |
| #5062 | closed | 11-13 | TP2 c32 AMD monokernel + shortest-prefill-first |
| #5096 | closed | 11-16 | fastokens everywhere, TP2 c16/c24 caps, DP2 up to c128 (folded into #5034 per its body) [2H inference from overlap] |
| #4770 | open | 11-03 | experiment: SMG router for MI355X DP-attention routing |

DSv4.1-Flash SGLang, NVIDIA (PD-relevant):
| PR | State | Dates | Content |
|---|---|---|---|
| #3598 | merged | 09-29..10-08 | GB300 Dynamo+SGLang agg and 1PxD recipes (first PD) |
| #3860 | closed | 10-09 | GB300 Dynamo-SGLang disagg 2P TTL fix |
| #4180 | merged | 10-16..10-19 | GB300 TP4/TEP2 agg and DEP2/DEP16 disagg |
| #4303 | merged | 10-19..10-22 | Mooncake external linking, revised P topology, prefill KV routing vs decode RR |
| #4515 | merged | 10-25..10-26 | disagg image bump |
| #4595 | merged | 10-28..10-30 | prefill HiCache host tier replaces Mooncake linker; sglang#46404 (DSpark sim bonus fix) |
| #4679 | merged | 10-30 | append TP2/EP2 c16 and 3P1D c1228 |
| #4673 | merged | 10-30..11-06 | retune on 302b78cc; c5540/c7480 points; Little's-law sizing |
| #4997 | merged | 11-11..11-13 | image 314bce7c; DEP32 c3018 point; current curve |
| #5065 | open | 11-13.. | megakernel agg c4/c8/c32 (low-latency end) |
| #4774 | open | 11-04 | experiment: SMG router for GB300 |
| #4328 | closed | 10-19 | B200 Dynamo+SGLang 2P1D WIP (no numbers) |
| #4900, #4627, #4094, #3744 | merged | | B300 SGLang agg curve (503,971 HiCache DEP2 c256 now) |
| #4111, #3745, #4544 | merged | | B200 SGLang agg |
| #4112, #3927 | merged | | GB200 SGLang agg |

Reference MI355X vLLM (newer than 11-19): #5151 merged 11-21 (curve rerun, 427,794); #5098 open (DEP2 MegaMoE
c128-384); #5125/#5158 open (TP4 c1-48 caps); **#5185 closed / #5195 open (one image `deepseek-v41-flash-8a13616`,
DEP8 c256-c1024, delayer, amd_kernels, static expert plan S49; CI 515,633 @ c1024; REJECTED 11-25 by sign-off bot)**;
#5189 open (same DEP8 with cross-DP prefill hold, vllm#66927); #5238 closed (image bump). Other: #5100 closed
(GB200 llm-d vLLM 2P1D DEP8/DEP4).

DeepSeek-V4-Pro (not Flash) MI355X SGLang PD with MoRI+UMBP: #2823 (09-15), #3664 (10-04), #4186 (10-16..10-21,
`v0.5.22-rocm720-mi35x-20261019`, power-of-two decode routing at c192-512, MegaMoE prefill EPLB at c512) [FH
pr_4186.json]; the recipe dir is absent from the current tree [FH]. Published DSv4-Pro AgentX on MI355X [FH API
`/api/v1/benchmarks?model=DeepSeek-V4-Pro&sequence=agentic-traces`, saved `debug/ix/dsv4pro_20261127.json`]:
best `mori-sglang` PD row 446791 (10-28, run 40473082761, image `v0.5.22-rocm10-mi35x-20261026`): 1P TP8 DPA
EP8 (8 GPUs) + 1D TP8 DPA EP1 (8 GPUs), c512, KV offload on, draft-model spec: **79,806 tok/s/GPU, p90 intvty
60.6, TTFT p50/p90 20.2/69.4 s**. Best colocated SGLang row 446922 (10-29): TP8 DPA EP8, 8 GPUs, c384, offload on:
82,903 @ p90 18.3, TTFT p50/p90 10.7/48.6 s. ATOM colocated 88,430 @ 21.0 (c384, 10-15). So for DSv4-Pro on
MI355X the published SGLang PD point (16 GPUs) is at about the colocated per-GPU throughput with ~3.3x the p90
interactivity [FH arithmetic on those rows]; this is a different model (Pro) and an older image.

---

## 6. NVIDIA SGLang PD vs our MI355X SGLang PD-A, knob by knob

Ours: `dsv41_vllm_pd_20261119/scripts/sgl/s3_pd_lib.sh` (common flags :72-99, router :146-152) and
`s3_pd_a_p4d4.sh` [FH script defaults; the exact values of the 136,868 run are 2H from the task context].

| Knob | GB300 Dynamo-SGLang (best 2 points) | Our PD-A | Same? |
|---|---|---|---|
| GPUs P : D | 18 : 16 (c7480), 14 : 16 (c5540) | 4 : 4 | P share higher on GB300 |
| Prefill workers x shape | 9 or 7 x (TP2 DP2 EP2 DPA) | 1 x (TP4 DP4 EP4 DPA) | no: many small vs one |
| Decode | 1 x DEP16 (DP16 EP16 DPA), EPLB 16 redundant | 1 x DEP4, no EPLB | no |
| Concurrency (sessions/GPU) | 7480 (220), 5540 (185) | 256 (32) | no |
| Decode running cap / graph bs per rank | 192/192, 96/96 | 64/64 (script default MRR=CONC) | |
| Decode extra slots | 256 | default (None) | no |
| Prefill MRR / chunk / max-prefill-tokens | 128 (64/rank) / 65536 / 32768 | 256 / 65536 / default | partly |
| Prefill KV tier | HiCache host DRAM, ratio 1.2, write_back, direct, page_first_direct | none | no |
| Prefill routing | Dynamo KV router, session affinity TTL 14400 s, KV events from prefill | sglang-router `cache_aware` prefill, `--dp-aware`, `FORCE_QUERY_PREFILL_DP_RANK=1` | different mechanism |
| Decode routing / DP balance | round robin, `total_requests` (c7480) / `total_tokens` (c5540) | round robin, `follow_bootstrap_room` default (`PD_LB`) | no |
| Transfer | Mooncake RDMA, custom mem pool, MNNVL | MoRI (run), Mooncake available | no |
| stream-interval | 32 both roles | default 1 | no |
| SWA prefix tails / bounded replay | 2048, encoder + decoder replay on | 12288, replay off by default on ROCm PD | no |
| mem-fraction P / D | 0.85 / 0.75 | 0.85 / 0.85 | D differs |
| Attention / MoE backend | flashmla_mega / megamoe (NVIDIA-only) | ROCm dsv4 / aiter | n/a on MI355X |
| Engram | P host table per_rank; D `ENGRAM_PEER_SHARDS=1` | host table `shared` both | differs |
| Spec | DSpark block 5, num-steps 5 | DSpark block 5 | likely same |
| Prefill delayer / interval | n/a in PD recipe | n/a | |

Points in that table that are not transferable as-is: flashmla_mega, megamoe, deep_gemm settings, MNNVL. On MI355X
the equivalent MoE/attention paths are aiter / ROCm kernels; whether EPLB and wide DEP decode run on the ROCm SGLang
image 6be0d75 was not checked in this lens (open question Q2).

---

## 7. Open questions (each with the measurement that would answer it)

- Q1. Is our PD-A prefill-bound? GB300's recipe authors size concurrency so prefill always has queued work (#4673,
  2H); our P GPUs are ~100% busy with D at ~17.5 of 64 running per rank (task context, 2H). Answer by reading
  `sglang:num_queue_reqs` / `num_prefill_*` and decode `num_running_reqs` per rank over the 1200 s window of the
  PD-A run (llm-pd-bottleneck-finder method), and by a P:D GPU-ratio change at fixed total (e.g. 6P:2D, which our
  P6D2 attempt failed to bring up).
- Q2. Do wide DEP decode (DP8 EP8 on 8 GPUs of a second node, or DP>4 across nodes) and EPLB start on the ROCm
  SGLang image 6be0d75 with MoRI? Read `deepseek_v4.py` EPLB / megamoe guards in `source/sglang_6be0d75` and try
  a 2-node bring-up.
- Q3. What do the server-side `prompt_total` / `computed` counters double-count in Dynamo-SGLang PD and vLLM JSONs
  (2.00x the client input)? Read `infx/results/agentic/server_metrics*` in the IX clone and the sglang/vLLM metric
  definitions; until then do not use server computed-token rates to compare prefill load across stacks.
- Q4. How much of GB300's per-P-GPU input rate (2.0M tok/s) comes from the host tier (15.5% CPU hits) vs device
  radix with KV-aware routing? Their own A/B (#4595) is 2H; on MI355X, A/B prefill HiCache on/off in PD.
- Q5. The DSv4-Pro MI355X MoRI-SGLang PD row (79,806, section 5) ran 1P:1D with equal GPUs and TTFT p50 20 s; its
  server logs / timeslices (run 40473082761 artefacts) would show whether that PD was prefill- or decode-limited.
  Not downloaded in this lens.
- Q6. Will #5034 / #5195 land on the dashboard and at what numbers? Watch the PRs; #5195's DEP8 c1024 515,633 is a
  colocated 8-GPU vLLM number above our PD target (486,737), CI-measured but rejected for merge on 11-25.
