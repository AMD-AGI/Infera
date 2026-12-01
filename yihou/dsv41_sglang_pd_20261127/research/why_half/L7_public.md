# L7 - Public research (web + GitHub): what is new since 2026-11-27 and not in public_material.md / ix_sglang_dsv41.md

Written 2026-11-29 (UTC). Scope: public material relevant to "why SGLang PD (223,695 tok/s/GPU at 64 sessions/GPU) reaches
less than half of vLLM PD (503,150 at 176 sessions/GPU)" for DeepSeek-V4.1-Flash AgentX on MI355X.

Method and limits:
- Baseline reading: `research/public_material.md` (11-27) and `research/ix_sglang_dsv41.md` (11-27). Everything those two files
  already state is NOT repeated here.
- Sources: (a) InferenceX PR JSON dumps saved by an earlier attempt in `why_half/L7_raw/ix_{5034,5169,5189,5195,5210,5271,5272,5278}.json`
  (read with `python3 -I`; body, comments, files) - first-hand as text; (b) the WebSearch tool, 21 calls, of which 11 returned an
  org-policy error (`vertexai.allowedPartnerModelFeatures ... web_search`) and returned nothing; (c) one code read in the local
  SGLang tree matching our image (`debug/sglang_6be0d75`).
- No curl/gh/wget used (per brief). WebSearch results are search-engine summaries of pages, not pages I fetched: every claim that
  comes only from a WebSearch summary is tagged **[2H]** even when the URL is given. PR-body numbers measured locally by an author
  are [2H] as measurements even when the PR text itself is [FH].
- Topics I could not search because the tool failed: aiter a4w4 prefill MoE for SGLang; SWA-prefix retention / hit rate on SGLang;
  vLLM prefill-hold scheduler details (#66927 / #65655); InferenceX MI355X SGLang image bumps after 11-27. Listed as open in section 6.

---

## 0. Summary (inverted pyramid)

1. **Still no public SGLang PD number for DeepSeek-V4.1-Flash on MI355X** (search 11-29, two queries) [2H: WebSearch summaries,
   section 1]. The only public V4.1 PD numbers on AMD remain vLLM-based: our llying reference (not public), TileRT c1, and new on
   11-21..11-27 **MI325X vLLM 1P1D (P TP2+DPA, D TP4 monokernel, NIXL), 458.51 "tok/s/chip" at c128** (InferenceX #5169 closed ->
   #5272 open) [FH `L7_raw/ix_5272.json` body]. 458.51 is far below any of our numbers; the unit/definition ("tok/s/chip") is not
   stated as the IX `tput_per_gpu` metric, so it is not compared here.
2. **New colocated MI355X comparators, all measured by the PR authors (not CI):**
   - vLLM DEP8 (TP1xDP8+EP8, 8 GPUs) local 3600 s: c1024 **508,363** total tok/s/GPU, TTFT p50/p90 2.74/5.71 s, p90 interactivity
     29.4; c512 350,591; c256 205,990 (#5195 body) [FH text, 2H measurement]. CI of the same PR gave 515,633 at c1024 (already in
     ix_sglang_dsv41.md). #5189 = same DEP8 with the cost-based cross-DP **prefill hold** scheduler (vllm#66927) instead of the
     delayer (vllm#65655); body has no result table [FH `ix_5189.json`].
   - ATOM DEP8 on `rocm/atom-dev:nightly_202611290027-perf` (#5271, opened 11-27): c512 **363,952**, c384 293,059, c256 213,859,
     c128 101,605 total tok/s/GPU (local 3600 s), with Mooncake Store CPU-DRAM offload 2 x 256 GiB and 4 API servers [FH
     `ix_5271.json` body]. ATOM image bump #5210 (11-24) shows the CI table of the 11-13 baseline only (DEP2 c256 389,350) [FH].
   - GB200 TokenSpeed DEP4 + SMG router (#5278, opened 11-28): c512 **614.6k** tok/s/GPU at P90 93.7, prefix hit 96.59%, with
     80 GB/rank host L2 KV store and session-tree sticky routing [FH `ix_5278.json` body; local, unofficial].
   None of these is PD; they bound what a 4-8 GPU group of MI355X/GB200 delivers colocated on the same workload.
3. **Public evidence that host-tier KV offload + prefix hit rate dominate AgentX throughput** (new, 11-23): vLLM blog "Skip the
   DRAM Tier" (Kimi-K3, 16x MI355X, 1P1D TP8+TP8 per WebSearch summary): "a 1% gain in KV hit rate was worth ~10% more
   throughput"; "KV cache hit rate explained 96% of the throughput variance"; for hybrid models `--prefix-cache-retention-interval
   7168` raised hit rate 91.4% -> 95.6% and throughput +33%; TTFT for a 128K prefix 0.45 s (DRAM hit) / 0.84 s (NVMe hit) /
   7.7 s (recompute) [2H: WebSearch summary of https://vllm.ai/blog/2026-11-23-skip-the-dram-tier]. vLLM recipe page summary: at
   V4.1 DP2 c384 on MI355X, "UMBP restores 21.5% of prompt tokens, halves the prefill computed, doubles throughput" [2H]. Our
   SGLang PD has no host tier on P (cookbook: "HiCache is not offered on MI355X") [2H search summary of docs.sglang.io], while
   llying's R14 runs UMBP on P with a 428,199 MiB pool [FH `research/llying_latest.md` section 2]. Whether prefix hit rate differs
   between our SGLang PD and llying's vLLM PD is **not established in this lens**; it is the first measurement to pull (section 6, Q1).
4. **SGLang issue #53123 (H200 PD, ~11-25): prefill scheduler thread dominated by a per-request torch indexer loop**; flag
   `SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL=1` moved max sustainable rate 50 -> 65 QPS on same-node 4P+4D, after which prefill GPU
   throughput (~36-37k new tok/s on 4 GPUs) was the limit [2H: WebSearch summary]. **Code read: that specific path is not used on
   HIP in our image** - `_use_deep_gemm_prefill()` is False on ROCm, but `DeepseekV4HipRadixBackend._low_ratio_index_topk` routes
   extend batches to `low_ratio_index_topk_hip_extend` instead of `DenseBlocksBackend._torch_consume_prefill` [FH
   `debug/sglang_6be0d75/python/sglang/srt/layers/attention/deepseek_v4_backend_hip_radix.py:3473-3507`,
   `.../dsv4/v41_indexer/__init__.py:74-75`, `.../dsv4/v41_indexer/dense_blocks.py:83-91,219-250`]. The HIP extend path has its
   own Python per-request loops (`fill_identity_requests`, list comprehensions over `seq_lens_cpu`) [FH
   `.../dsv4/low_ratio_backend_hip.py:491-570`]; their share of the prefill scheduler thread is unmeasured.
5. **vLLM's MI355X DEP8 uses a router listen-backlog shim (4096) because vllm-router 0.1.14's hard-coded backlog 128 resets
   connections in the AgentX warm-up burst** (#5195 body) [FH text]. llying's R14 uses the same lever on the Infera router [FH
   llying_latest.md]. Whether `sglang_router` has a comparable backlog limit was not checked (section 6, Q4).
6. Nothing public found on llying's vLLM PD work beyond what llying_latest.md has (Infera README has no V4.1 example) [2H search].

---

## 1. Public SGLang / AMD PD material for DSv4.x on MI355X (new pointers only)

| Item | URL | Date | Content | Tag |
|---|---|---|---|---|
| SGLang #39396 docs: MI355X PD recipes for DeepSeek-V4 (Pro), three strategies | https://github.com/sgl-project/sglang/pull/39396 | n/a in summary | MoRI-IO transport; Low-Latency TP-only up to c8, Balanced TP-only up to c96 with HiCache on prefill, High-Throughput TP8/DP8 up to c256; MTP 3-1-4 because "DSpark cannot run under" PD at the time; marked "Not Verified" | [2H search summary] |
| SGLang #49443 AMD nightly of IX AgentX DSv4.1 curve on MI35x | https://github.com/sgl-project/sglang/pull/49443 | n/a | 13 colocated points (TP2 c1-c32, TP4 c1-c16, TP2 DPA c32/c64); no PD | [2H] |
| SGLang #46576 V4.1-Flash NIXL CPU-buffer PD (confidential computing) | https://github.com/sgl-project/sglang/pull/46576 | n/a | CC-only path | [2H] |
| SGLang #48351 compile HIP FP4 prefill schedule kernels before serving | https://github.com/sgl-project/sglang/pull/48351 | n/a | JIT warm-up of prefill schedule kernels on HIP; no number in summary; not listed in public_material.md | [2H] |
| SGLang #53033 (earlier copy of #53097 token-parallel prefill on gfx950) | https://github.com/sgl-project/sglang/pull/53033 | n/a | built on `rocm/sgl-dev:v0.5.23-rocm724-mi35x-20261116`; #53097's branch "has not run on a GPU"; pure-TP only (does not apply to our DPA4 P) | [2H] |
| SGLang issue #52732 V4.1 CP8 + Mooncake external storage amplification | https://github.com/sgl-project/sglang/issues/52732 | n/a | 15.7x amplification cut by 93.63%; author: "a capacity result, not a throughput claim" | [2H] |
| SGLang issue #53123 SM90 prefill indexer per-request loop | https://github.com/sgl-project/sglang/issues/53123 | ~2026-11-25 | see section 0 item 4; image `nightly-dev-20261122-e96e9675`, 8xH200 same-node 4P(TP4/EP4)+4D(TP4/EP4), Mooncake, sgl-router | [2H]; HIP code path [FH] |
| LMSYS blog PR reviews (#459 H200, #464 H20) | https://github.com/lm-sys/lm-sys.github.io/pull/459, /pull/464 | 11-05 / 11-19 | reviewer: H200 prefill command enables CP + breakable prefill graphs + bounded replay together while section 2 says unsupported; H20: reproducibility from upstream questioned | [2H] |

Searches that returned no MI355X SGLang V4.1 PD recipe or result: "SGLang DeepSeek-V4.1-Flash MI355X PD disaggregation prefill
decode", "InferenceX DeepSeek-V4.1-Flash MI355X sglang disagg agentx pull request" (both 11-29) [2H].

## 2. InferenceX PRs not covered by ix_sglang_dsv41.md (all [FH] from `L7_raw/`, numbers are author-local unless stated)

| PR | State (as dumped) | Dates | HW / engine / shape | Key numbers | PD-relevant content |
|---|---|---|---|---|---|
| #5169 -> #5272 | closed -> open | 11-21 / 11-27..11-28 | MI325X vLLM 1P1D, P TP2+DPA, D TP4 monokernel, NIXL | c128 decode cap 132, engram offload on D: 458.51 tok/s/chip @ P90 21.39; c128 cap 112 VRAM engram 411.48 @ 32.36; c64 308.29; c32 192.71 | needs vllm#66159; "Improves low interactivity"; files touch `infx/launch/drivers/srt/lanes.py` |
| #5189 | open | 11-23..11-24 | MI355X vLLM DEP8 c256/512/1024 | no result table in body; CI sweep runs 45129555064, 45131349590 dispatched | prefill hold `prefill-hold-ttft-target 15`, weight 1.0 (c256) / 0.5 (c512, c1024); rejects `prefill-schedule-interval > 1`; same image `deepseek-v41-flash-8a13616` |
| #5195 | open (bot REJECTED 11-25) | 11-23..11-25 | MI355X vLLM DEP8 | local 3600 s: c256 205,990 (TTFT 1.54/3.66 s, p90 int 194.8), c512 350,591 (1.95/5.09, 96.0), c1024 508,363 (2.74/5.71, 29.4), requests 40,447 / 72,622 / 110,797; #5056 CI baseline (cadence scheduler, no delayer): c256 185,582, c512 258,693 | `max-num-seqs 128` (160 at c1024), `max-num-batched-tokens 32768`, `long-prefill-token-threshold 8192`, cudagraph 1024, `aiter_mega_moe`, MoRI, amd_kernels with static expert placement 49 slots/rank (`expert_plan_S49.npz`), delayer `prefill-max-wait-ms 5000` + `prefill-schedule-interval 96`; router listen backlog shim |
| #5210 | open | 11-24..11-28 | MI355X ATOM image bump to `nightly_202611241524` | body shows only 11-13 baseline (DEP2 c256 389,350; c128 264,138); comments: validated runs 45481144008, 45525688815, 45525736006 | - |
| #5271 | open | 11-27..11-29 | MI355X ATOM DEP8 / DEP4 / TP4 / TP8 | DEP8 c512 363,952 @ p90 148.4; c384 293,059; c256 213,859; c128 101,605; DEP4 c64 (900 s) 100,254 | Mooncake Store CPU-DRAM offload 2x256 GiB (DEP8), 4 API servers; online EPLB, no redundant experts; shared expert separate FP8 GEMM |
| #5278 | open | 11-28 | GB200 TokenSpeed DEP4 + SMG | c256 355.4k, c288 396.5k, c352 469.3k, c448 548.1k, c512 614.6k (P90 93.7, TTFT p50 1.79 s, hit 96.59%) | SMG `--grouped-dp-sticky hash` over `x-dynamo-parent-session-id` / `x-correlation-id`; 80 GB/rank host L2 KV + 16 GB/rank retraction snapshot; `prefill-single-round: true` |
| #5034 | open | no new comment after 11-21 | MI355X SGLang colocated | unchanged since ix_sglang_dsv41.md | - |

Arithmetic on these [2H]: #5195 local c1024 508,363 over 8 GPUs at 128 sessions/GPU vs our SGLang PD 223,695 at 64 sessions/GPU
(24 GPUs). #5271 ATOM DEP8 c512 363,952 at 64 sessions/GPU, the same sessions/GPU as our PD c1536. These are colocated vs our PD,
different engines and images; they are context, not an explanation.

## 3. vLLM-side public items (new)

| Item | URL | Date | Content | Tag |
|---|---|---|---|---|
| vLLM issue #69993 "PD disagg with DeepSeek-V4.1-Flash and MoRI-IO" | https://github.com/vllm-project/vllm/issues/69993 | 2026-11-25 | 1P1D on MI325 (P TP2, D TP4, `--kv-connector moriio`) fails with the official agg recipe; dspark config must be set on P or the KV-cache group count mismatches | [2H] |
| vLLM RFC #56506 V4.1-Flash on ROCm | https://github.com/vllm-project/vllm/issues/56506 | 2026-09-11 | TP4 decode step at 25.6 ms ITL issues 14,020 kernel launches; 85% of each layer's 350 launches from mHC; indexer second-largest block after MoE GEMMs | [2H] |
| vLLM recipes page DSv4.1-Flash | https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash | n/a | MI355X: DP2 + UMBP at c256/c384, DEP8 c256-c1024 behind consistent-hash vllm-router; UMBP at c384 restores 21.5% of prompt tokens, halves prefill computed, doubles throughput; at c128 UMBP -4.7% | [2H] |
| vLLM blog "Skip the DRAM Tier" | https://vllm.ai/blog/2026-11-23-skip-the-dram-tier | 2026-11-23 | see section 0 item 3; segment size 256 MiB: hit 94.45% -> 95.65%, p90 TTFT 63.0 -> 21.3 s, +15.6% tput (Kimi-K3, 70 sessions); touch hints for GPU hits +2-4% | [2H] |
| vLLM PR #68556 GB300 Dynamo-vLLM AgentX presets from IX #5015 | https://github.com/vllm-project/vllm/pull/68556 | n/a | DEP2 prefill workers + one DEP16/DEP32 decode, c3200 (5P1D) / c6600 (7P1D) / c10288 (12P1D) | [2H] |
| InferenceX #4755 TileRT note on Mooncake ROCm wheel | https://github.com/SemiAnalysisAI/InferenceX/pull/4755 | n/a | PyPI `mooncake-transfer-engine-rocm 0.3.13.post1` built without `ENABLE_MULTI_PROTOCOL`, so "every write goes over HIP IPC, even across nodes", ionic provider kernel ABI 1 only; they swapped in Mooncake 0.3.13 multi-protocol | [2H]; relevance to our image's Mooncake build unverified (Q5) |
| AA-AgentPerf (Artificial Analysis) | https://x.com/ArtificialAnlys/status/2110418457833697531 | 2026-10-14 | MI355X DSv4.1-Flash: single agent 647 tok/s (B300 652); ~128M tok/s per MW at 100 tok/s/user vs ~193M B200, ~220M B300; ROCm nightly/dev vLLM and SGLang | [2H] |

## 4. Mapping to the "why half" question (observations only)

| Public observation | Our setup (per brief / other lenses) | What it would take to know if it matters |
|---|---|---|
| Host-tier KV hit is the dominant AgentX throughput variable on MI355X (vLLM blog, UMBP recipe note) [2H] | SGLang PD P: no HiCache tier (brief flags list none); llying R14 P: UMBP 428 GB [FH llying_latest.md] | per-request cached-token fraction on P for s6-p16d8 vs llying R14 (Q1) |
| vLLM MI355X DEP8 and llying use a 4096 listen backlog because 128 resets connections at warm-up [FH #5195 text] | sglang_router `--pd-disaggregation --dp-aware` | errored/retried requests in s6 aiperf export; router socket backlog (Q4) |
| vLLM prefill scheduling levers (delayer `prefill-max-wait-ms 5000` + interval 96; or cost-based hold #66927) are part of every MI355X DEP8 point [FH #5189, #5195] | SGLang P: `shortest-prefill-first`, MRR 512, chunk 65536; P waiting ~149-161 per engine at c2048 (brief) | not a public question; see L3/L8 lenses |
| ATOM / TokenSpeed / vLLM colocated recipes all use session-sticky or consistent-hash routing plus a host KV tier [FH #5271, #5278; 2H recipe page] | router dp-aware, prefill cache-aware per earlier phase notes [2H] | hit-rate per P engine and per DP rank (Q1) |
| HIP prefill indexer is not the H200 per-request torch path (#53123) [FH code] | P prefill rate per GPU (L2 lens) | py-spy dump / CPU profile of a P scheduler process under load (Q3) |

## 5. Corrections / updates to the 11-27 notes

- public_material.md 0.1 / ix_sglang_dsv41.md 0.1 ("no public MI355X SGLang V4.1 PD number") still holds as of 11-29 [2H search].
- ix_sglang_dsv41.md section 2 lists MI355X vLLM numbers through #5195 CI; add #5195 local table, #5189 (prefill hold) and ATOM
  #5271 DEP8 (section 2 above) [FH].
- public_material.md 2.4 said "optimistic prefill with request-owned speculative KV" PR not found; not re-searched (tool errors).

## 6. Open questions (each with the measurement that would settle it)

- **Q1 (highest value).** Is the prompt prefix-hit fraction of our SGLang PD (c1536/c2048) lower than llying R14's? Pull, from
  `runs/s6-p16d8-c1536/bench/profile_export*.json` and the P server logs, cached-token / input-token totals per engine, and the
  same from `llying_repro` logs (vLLM prefix-cache hit counters + UMBP hits). The public material says 1 pt of hit rate ~ 10%
  throughput on a similar workload [2H]; a difference of a few points would be material.
- Q2. Does a host KV tier work on the ROCm SGLang PD prefill for V4.1 (cookbook says HiCache not validated on ROCm for this model
  [2H]; AMD's own #52769/#52770 measured "hicache" colocated [FH in public_material.md])? A/B: P with `--enable-hierarchical-cache`
  on one P engine, same router, FAST screen.
- Q3. What fraction of a P scheduler thread is CPU-side per-request work (HIP extend indexer loops, scheduling) vs GPU forward?
  py-spy (or `SGLANG_ENABLE_TORCH_PROFILER` CPU trace) on one P rank during c2048.
- Q4. Does `sglang_router` drop/reset connections in the AgentX warm-up burst at c1536-c2048 (the vLLM-router backlog-128 issue)?
  Count client errors / retries in `client.log` and aiperf error records for s6-p16d8-c1536/c2048.
- Q5. Is the Mooncake in `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` built with multi-protocol RDMA, or does any path fall
  back to HIP IPC (the TileRT note)? Read Mooncake startup lines in `runs/s6-p16d8*/p*/server.log` (protocol/device selection).
- Q6 (tool-blocked). Public status of aiter a4w4 prefill MoE for SGLang; SGLang SWA prefix retention analogue of vLLM
  `--prefix-cache-retention-interval`; vLLM #66927 / #65655 design notes; any MI355X SGLang image after 20261111. Re-run these
  WebSearch queries when the tool policy allows.
