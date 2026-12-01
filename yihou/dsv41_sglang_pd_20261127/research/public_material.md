# Public material: SGLang + DeepSeek-V4.1-Flash, PD disaggregation, MI355X (lens c)

Written 2026-11-27 (UTC ~05:00-06:00). Scope: what public sources (GitHub sgl-project/sglang PRs/issues,
SemiAnalysisAI/InferenceX PRs + recipes + API, LMSYS blog, AMD blogs, DeepSeek DeepInfer docs, web search)
say about raising SGLang PD AgentX tok/s/GPU for DeepSeek-V4.1-Flash on MI355X (gfx950).

Evidence labels: **[FH]** = I read the PR body / page / data file myself (pointer given; local copies under
`debug/sglpr2/`, `debug/sglpr/`, `debug/web/`, `debug/ix/`). **[2H]** = second-hand (web-search summary, someone
else's paraphrase) or my inference. A PR body is first-hand evidence of *what the author reported*, not of the
number being reproducible on our stack.

Reference numbers from the task brief (not re-verified here): vLLM PD llying R4 1P1D 486,737 tok/s/GPU
(our repro 489,954); SGLang IX #5034 colocated DP4+EP4 c256 249,096 (CI) / 250,044 (repro); our SGLang PD-A
(P DPA4 EP4 + D DPA4 EP4, MoRI, c256) 136,868 over 8 GPUs (FAST-1200 screen).
Image under study: `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`, sglang `6be0d75ae`
(= main commit of 2026-11-11T09:02:44Z [FH: `gh api repos/sgl-project/sglang/commits/6be0d75ae`]).
Everything merged after 2026-11-11T09:02Z is NOT in our image.

---

## 0. Most important findings (inverted pyramid)

1. **No public SGLang PD number for DeepSeek-V4.1-Flash on MI355X exists.** InferenceX's MI355X DSv4.1 rows are
   all aggregated for SGLang (best published: DP2 c64 181,052 tok/s/GPU, 2026-11-17) [FH: `debug/ix/table_20261127.txt`,
   `debug/ix/key_rows_20261127.txt`]. The only MI355X DSv4.1 disagg row on IX is TileRT P1x(TP4)+D1x(TP8) c1
   [FH: same table]. Open InferenceX PRs as of 11-27 contain no MI355X SGLang DSv4.1 disagg recipe
   [FH: `gh pr list -R SemiAnalysisAI/InferenceX --search "dsv41 ..."`, `debug/sglpr2/ix_prs_since1115.tsv`].
2. **AMD's own open SGLang PRs report ~400k "tok/s" for colocated DSv4.1-Flash DEP2 (2x MI355X) at AgentX c256 with
   HiCache** (#52769: 397,450 -> 410,744; #52770: 400,332 -> 405,497) [FH: `debug/sglpr2/52769.json`, `52770.json`].
   The PR bodies do not state whether this is per GPU or total, nor the run length. If it is the AgentX
   tok/s/GPU metric (the IX ATOM DEP2 c256 row is 389,350/GPU [FH: table], which makes per-GPU plausible [2H]), this
   colocated SGLang shape is ~1.6x our #5034 repro and ~0.82x the vLLM PD target, on a branch stack that is not in
   our image. **This is the single most actionable public pointer; it is unverified and must be measured.**
3. **Public PD shapes that win on NVIDIA use many small prefill instances (DEP2) + one wide-EP decode, with
   HiCache on prefill**: IX GB300 Dynamo+SGLang 9P(DEP2)+1D(DEP16) c7480 = 1,071,944 tok/s/GPU vs GB300 SGLang agg
   c160 = 340,890 [FH: `debug/ix/key_rows_20261127.txt`; recipe
   `debug/ix/IX/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/dsv41flash/sglang/gb300-fp4/agentx/disagg-dep16-hicache-variants.yaml`].
   DeepSeek's own guidance (DeepInfer deployment Q&A): prefill "use the smallest EP/DP that HBM allows" (EP2-8),
   decode as wide as possible (EP64-128), P:D GPU ratio "roughly 1:1"; CP is "up to 5% slower than DP end to end"
   and they do not use TP when the model fits [FH: `debug/web/deepinfer_deploy_qa.md` lines 47-67, 91].
   Our PD-A uses DPA4+EP4 on *both* roles; the public direction for prefill is the opposite of "bigger".
4. **AMD SGLang perf work for DSv4.1 on gfx950 after our image is large and almost entirely unmerged**: a 5-PR stack
   by kkHuang-amd (#51265-#51269), #52769, #52770, #53023, plus amd-pedghazi's #53097 (token-parallel prefill),
   #49283/#49284/#49330 (Mega-mHC seams), #48641 (exact decoder tail in HIP BCG), #51140 (split-K sparse decode).
   Reported serving deltas are each +1% to +6% at c128-c256 DEP2 (table in section 3) [FH: PR bodies].
   Only #44265 (Mega-mHC prefill dispatch to aiter, merged 2026-11-21) of the AMD DSv4 perf set merged after our image
   [FH: `debug/sglpr2/list_since1111.tsv`].
5. **ROCm PD-specific blockers in public PRs**: (a) KFD double-counting of NIC-pinned VRAM on amdgpu-dkms 6.18.4..>=7.1.9
   makes PD decode ranks die at first request when the registered KV pool is large, "Models with small weights per
   GPU, such as DeepSeek-V4.1-Flash, hit this at any usual fraction" (#51758 MoRI, #50938 Mooncake, both open) [FH];
   (b) HIP breakable prefill graph crashes with decoder SWA bounded replay (#51277, #49563, open) [FH];
   (c) DP-gather FP8 crash for V4.1 on HIP (#51209, open) [FH]; (d) cookbook 3.4 lists Mooncake or NIXL (not MoRI)
   as the transfer backends SGLang accepts for PD+DSpark [FH: `../dsv41_vllm_pd_20261119/research/sglang_cookbook_dsv41_pr52053.mdx` line 221],
   but the 6be0d75 code accepts MoRI: `deepseek_v4_hook.py:452` checks `disaggregation_transfer_backend not in
   ("mooncake", "nixl", "mori")`, plus static verify, DCP=1, decode CP=1, and prefill CP only with
   `--enable-prefill-cp --cp-strategy interleave` [FH: `../dsv41_vllm_pd_20261119/source/sglang_6be0d75/python/sglang/srt/arg_groups/deepseek_v4_hook.py:444-465`].
   The cookbook text is stale on this point.
6. **PD-generic scheduler/transport levers merged or open after 6be0d75** that target exactly the symptoms seen in
   PD-A (decode lightly loaded, P busy): decode lane balancing across DP ranks (#50467 open), first-token streaming
   (#50895 merged 11-17), non-blocking DSpark admission (#51349 open), router `--decode-dp-rank-policy` (#51415 merged
   11-19), Mooncake room sharding (#42163 open; notes MoRI has the same DP-residue queue problem, untouched),
   early KV send (#43811 open), just-in-time decode allocation (#48205 open), prefill poll-while-waiting (#52496 open).
   None reports an MI355X or DSv4.1-PD-on-ROCm number [FH: PR bodies].

---

## 1. Public performance numbers (DSv4.1-Flash, SGLang unless noted)

| # | Source (URL) | Date | Claim (verbatim numbers) | Applies to MI355X + DSv4.1-Flash + PD? |
|---|---|---|---|---|
| 1.1 | InferenceX API dump, `debug/ix/key_rows_20261127.txt`, `table_20261127.txt` (fetched by earlier attempt 11-27 04:36Z) | 2026-11-17 | MI355X SGLang (image `v0.5.23-rocm10-mi35x-20261111`) best = `tp2ep1dpa` c64 **181,052** tok/s/GPU; no MI355X SGLang disagg row [FH] | MI355X+V4.1 yes; agg only |
| 1.2 | same | 2026-11-13 / 11-21 | MI355X ATOM `tp2ep2dpa` c256 **389,350**; MI355X vLLM UMBP c256 408,873, c384 **427,794** [FH] | MI355X+V4.1 yes; agg; comparators |
| 1.3 | same | 2026-11-13 | GB300 Dynamo+SGLang disagg c7480 **1,071,944**, c5540 992,956, c3018 474,138; GB300 SGLang agg c160 340,890; B300 SGLang agg c256 503,971 [FH] | NVIDIA; shows PD >> agg at scale on GB300 |
| 1.4 | sglang #52769 https://github.com/sgl-project/sglang/pull/52769 (open) | 2026-11-24 | "Agentic serving at concurrency 256 (hicache): 397,450 -> 410,744 tok/s (+3.3%)", DEP2 on 2x MI355X; indexer logits 4.80 -> 3.30 ms/layer [FH] | MI355X+V4.1 yes; colocated; metric scope unstated |
| 1.5 | sglang #52770 (open) | 2026-11-24 | c256 hicache "+1.3% tok/s (405,497, 4 runs vs 400,332, 8 runs)"; engram gather 2.93 ms -> 254 us/layer at 16k prefill [FH] | same |
| 1.6 | sglang #51265 (open) | 2026-11-18 | DEP2 2x MI355X agentic c128: legacy 229,469 -> coalesce 235,185 tok/s (+2.5%; +2.2% other order) [FH] | same; no hicache stated |
| 1.7 | sglang #44660 (open, AMD kv-shard) | 2026-10-16.. | AgentX FULL 3600 s 1P1D vs agg TP8 tables, but on **DeepSeek-R1** corpus/model [FH: body header] | MI355X yes; not V4.1 |
| 1.8 | sglang #50895 (merged 11-17) | 2026-11-17 | GB300 DSv4.1 PD agentic 3600 s: 10P+DEP32 c4000 620.4k/GPU; 24P+DEP32 c10288 1,094.6k; 14P+DEP16 c6600 1,208.6k; PR effect throughput flat, p90 TPOT -3..-6% [FH] | NVIDIA; PD; shows P:D shapes |
| 1.9 | sglang #45265 (open) | 2026-10-20 | GB300 1P1D AgentX c160: +5.6% req/s, p90 TTFT 13.7 -> 1.8 s (encoder-only prefill); 10P+DEP16 c6400 906k vs 909k (tie) [FH] | NVIDIA; PD; Mooncake only |
| 1.10 | LMSYS H20 blog https://www.lmsys.org/blog/2026-11-19-deepseek-v41-h20 | 2026-11-19 | 1P1D 4+4 H20: TP4 baseline 847 -> 2,465 output tok/s; biggest steps "Prefill CP + decode DP" +81.6% output tput, FP8 DeepGEMM indexer +43%; TP MoE +5.9% vs EP4 (no a2a) [FH: `debug/web/2026-11-19-deepseek-v41-h20.txt`] | NVIDIA Hopper; PD; small concurrency (24) |
| 1.11 | LMSYS H200 blog https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization | 2026-11-10 (byline) | 1P1D 4+4 H200, P TP4 CP4 EP4, D TP4 DP4 EP4; combined: E2E -15..-64%, TTFT -41..-79%, TPOT +3..+52%, GSM8K 96.74 -> 95.38; chunk 8K -> 16K TTFT up to -31.3%; D running reqs/rank +10-20% after faster P [FH: `debug/web/2026-11-05-...txt` lines 60-66,168,232-233] | NVIDIA; PD; latency study, not AgentX tput |
| 1.12 | LMSYS DeepInfer blog https://www.lmsys.org/blog/2026-10-24-dsv41-deepinfer/ | 2026-10-24 | SGLang vs DeepInfer: prefill up to 1.04x on 4xGB300/B300; decode EP64 step 1.1-7.4% shorter; SGLang PD backends "Mooncake, NIXL or MORI"; MI355X listed as supported [FH: `debug/web/2026-10-24-dsv41-deepinfer.txt`] | NVIDIA numbers; no MI355X numbers |
| 1.13 | sglang #45729 (open) | 2026-10-22 | colocated 4xH20 CP4 + decode DP vs CP4 + decode TP: +4..+23% output tok/s [FH] | NVIDIA; colocated |
| 1.14 | sglang #51140 (open) | 2026-11-18 | 8x MI300X AgentX c32: output tput/GPU +6.0%, P90 interactivity +7.3% (split-K Triton sparse decode, h_q<=16) [FH] | gfx942 Triton path; on gfx950 the aiter path may not use this kernel [2H, not checked] |
| 1.15 | sglang #49563 (open) | 2026-11-10 | HIP: TP2 c32 agentic 107,569 -> 108,401 (tail graphs) / 108,039 (BCG + tail) tok/s/GPU; 128k ctx prefill TTFT 104 -> 48-82 ms [FH] | MI355X(?) [2H: gfx unstated in excerpt]; colocated |
| 1.16 | AMD MoRI UMBP article https://www.amd.com/en/developer/resources/technical-articles/2026/mori-umbp-empowers-amd-instinct-gpus.html | 2026-10-09 | **DeepSeek-V4-Pro** (not V4.1) MI355X SGLang PD: UMBP on/off same recipe (1P1D TP8+TP8) +8.3% tput/GPU, -35% P90 TTFT; TP4 P + TP8 D (12 GPUs) +26-34% tput/GPU vs TP8+TP8 at c16-48; "optimistic prefill with request-owned speculative KV" -27.7% P90 TTFT at c256; DSpark prefill slot-expansion host-sync removal -13..-16% P90 TTFT at c128-256 [FH: `debug/web/amd_mori_umbp.txt` lines 384-395] | MI355X+PD yes; V4-Pro not V4.1 |
| 1.17 | InferenceX blog "MI355X DeepSeek-V4-Pro on SGLang: 110.5x" https://inferencex.semianalysis.com/blog/mi355x-deepseek-v4-pro-sglang-110x-in-26-days | 2026-05-26 [2H: search snippet] | fetched to `debug/web/ix_mi355x_v4pro_110x.txt`, not read in detail | V4-Pro |

Notes:
- 1.4-1.6 are the only public MI355X V4.1 numbers at c128-c256 newer than #5034, and all are colocated DEP2.
- 1.8/1.3 show the public GB300 PD operating points sit at concurrency 3,000-10,000 with 20-100+ GPUs; their
  per-GPU numbers are not comparable to a 4- or 8-GPU MI355X 1P1D at c256-c640 [2H].

---

## 2. PD best practices for DeepSeek-V4.1 (public sources)

### 2.1 DeepSeek official (DeepInfer `doc/inference_deployment_qa.md`) [FH: `debug/web/deepinfer_deploy_qa.md`, fetched via `gh api repos/deepseek-ai/DeepInfer/contents/...`]
URL: https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- Attention DP with #DP = #EP for both roles (line 33).
- Prefill: "EP2-8 / DP2-8; use the smallest EP/DP that HBM allows" because "prefill already has a sufficiently large
  batch size per expert. Smaller DP/EP groups improve both data-parallel and expert-parallel load balance and reduce
  NVLink traffic" (lines 47, 55-57).
- Decode: "EP64-128 / DP64-128 (Wide-EP); use the largest EP/DP that the available GPUs allow" (line 49).
- CP: "up to 5% slower than DP end to end ... tends to worsen expert-parallel load balance"; TP not used when the model
  fits (lines 65-69).
- P:D: "1P + 1D is deployable. In practice the GPU ratio between P and D is roughly 1:1" (line 91).
- Prefill EPLB: 4 redundant experts/GPU, measured moe_lb 1.074 (EP4DP4) / 1.045 (EP2DP2) (line 127).
- Prefill scheduling: chunk size "not fixed but solved from a budget" with a quadratic cost model (line 143); prefill
  engines *pull* requests timed to the end of their current step (line 159).
- Decode LB balances request count AND total KV length per GPU (line 147).
- Decode KV offload: "No. Decode is not bound by cache capacity" (line 183).
- SWA KV and block KV share the same P->D transfer path (line 227). Decoder SWA bounded replay "nearly halving total
  prefill computation" (line 241).
- Applies: architecture-level guidance for V4.1-Flash; hardware is NVIDIA SM100 supernodes; ratio and EP sizes are
  for 64+ GPU decode, so the "1:1" is at that scale [2H].

### 2.2 IX GB300 Dynamo+SGLang PD recipe (the only published SGLang V4.1 PD AgentX recipe) [FH: recipe yaml above, IX checkout `921949e` 2026-11-26]
- Prefill: N x (TP2, DP2, EP2, DPA, dp-lm-head, `moe-a2a-backend megamoe`), `chunked-prefill-size 65536`,
  `max-prefill-tokens 32768`, `max-running-requests 128` (64/DP rank), `swa-prefix-tails 2048`, decoder **and encoder**
  SWA bounded replay, **HiCache** (`hicache-ratio 1.2`, `page_first_direct`, `direct` io, `write_back`), DSpark block 5,
  engram host table per_rank, Mooncake RDMA with custom mem pool, KV router with session affinity (TTL 14,400 s).
- Decode: 1 x DEP16 (or DEP32), EPLB on (16/32 redundant experts), `disaggregation-decode-extra-slots 256` (80 at DEP32),
  `load-balance-method total_tokens` (total_requests in two variants), `cuda-graph-max-bs-decode` 96/192 (18 at DEP32),
  `max-running-requests` 1536/3072/576, engram peer shards, fp32 lm head, no HiCache.
- Variants: 7P1D (prefill nodes 4 -> 7-8 DEP2 workers?) c5540; 9P1D c7480; 6P1D DEP32 c3018.
  GPU split for 9P1D: prefill 5 nodes x 4 GPUs = 20 (9 workers x 2 = 18 used) vs decode 4 nodes x 4 = 16 [FH: `nodes:` fields;
  exact worker packing per node is [2H]].
- Applies: NVIDIA-only kernels (megamoe, flashmla_mega); the *shape* (many DEP2 prefills + wide-EP decode + prefill
  HiCache + KV-aware router with session affinity) is transferable in principle [2H].

### 2.3 LMSYS Ant Group H200 / H20 blogs [FH: `debug/web/*.txt`]
- H200 (1P1D 4+4): P `--tp 4 --ep 4 --enable-prefill-cp --cp-strategy interleave --moe-runner-backend humming
  --moe-a2a-backend none --chunked-prefill-size 16384 --max-prefill-tokens 16384 --swa-full-tokens-ratio 0.05
  --mem-fraction-static 0.85 --tokenizer-worker-num 8 --detokenizer-worker-num 8 [--enable-decoder-swa-bounded-replay]`;
  D `--tp 4 --dp 4 --ep 4 --enable-dp-attention --enable-dp-lm-head --cuda-graph-max-bs-decode 256 --max-running-requests 384`;
  router `--pd-disaggregation --prefill-policy round_robin --decode-policy round_robin` (lines 263-286).
  Findings: indexer score-width 64-alignment (#45794), candidate-only scoring (#46003, E2E up to -22.1%), fused
  score epilogue (#45807, up to -18.2%), 16K chunks TTFT up to -31.3%, reduce-scatter CP MoE output (#47247, MoE comm
  -19.4..-21.7%), bounded replay with CP + DSpark (#47406, TTFT up to -46.7%). All 6 merged by 2026-11-10 at main
  `2d93fbfe` (line 336). Faster prefill raised TPOT 3-52% because decode ran +10-20% more requests/rank (line 168, 233).
- H20 (1P1D 4+4, c24, 61k shared + 4k unique input, 93% hit): Prefill CP4 + decode DP4 = largest gain (+81.6% output
  tok/s), then FP8 DeepGEMM indexer (#49066, +43%), BCG prefill (+4%), TP MoE instead of EP4-without-a2a (+5.9%),
  score tile budget (#49067), selection fusion (#49069), K-tile reuse in verify (#49068). Median prefill queue
  15 -> 0, decode queue 0 throughout. Also: colocated 4-GPU produced **more output tok/s/GPU than 8-GPU PD (371 vs 308)**
  for that workload; PD gave lower latency.
- Applies: Hopper kernels (DeepGEMM, humming) don't port; the parallelism direction (prefill CP or TP-MoE vs EP
  without a2a; decode DP attention) and the "check which queue is non-empty" method transfer [2H].
  Contrast: DeepSeek says CP is up to 5% slower than DP (2.1); Ant says CP4 >> TP4 for prefill. Neither compared CP vs
  DP2-instances on prefill [2H].

### 2.4 AMD MoRI UMBP (DeepSeek-V4-Pro, MI355X) [FH: `debug/web/amd_mori_umbp.txt`]
- KVCache Store Linker + MoRI UMBP bypasses per-rank L2 HiCache; dedups replicated MLA/indexer KV across TP ranks.
- Smaller prefill once the DRAM tier exists: TP4 P + TP8 D beats TP8 + TP8 by 26-34% tput/GPU at c16-48.
- "Optimistic prefill with request-owned speculative KV": prefill starts before decode bootstrap; -27.7% P90 TTFT
  at c256. I did not find the SGLang PR for it: `gh pr list --search "optimistic prefill"` returns unrelated PRs; the
  closest public analogues are #48205 just_in_time decode allocation (open) and #45337 prefill_complete policy (open)
  [FH: search output]. The DSpark prefill slot-expansion host-sync fix is #40111 (merged 2026-09-22, so in our image) [FH: gh search].
- Applies: MI355X + SGLang + PD yes; model V4-Pro (different KV layout, ratios 4/128) so magnitudes may not carry [2H].

### 2.5 Older generic SGLang PD/EP guidance
- LMSYS "PD + large-scale EP on 96 H100" (2025-05-05) https://www.lmsys.org/blog/2025-05-05-large-scale-ep/ -
  DeepSeek-V3: DeepEP, DeepGEMM, EPLB, TBO. [2H: search summary only, not re-read]. TBO on AMD: #44492 (MoRI EPv2
  AsyncLL for TBO, open) [FH title/motivation only].
- LMSYS MoRI blog (2026-05-28) https://www.lmsys.org/blog/2026-05-28-mori/ - DeepSeek-R1 FP8 TP8: MoRI-IO ~10%
  higher throughput than Mooncake; MoRI supports SWA/NSA state transfer and TP-mismatch [2H: search summary].
- NVIDIA Dynamo docs v1.6.1 DSv4.1-Flash recipe (GB200, TP4+TP4, "not benchmarked") reportedly says SGLang refuses
  DSpark under PD [2H: search summary; contradicted by later IX recipes and cookbook 3.4, so stale].

---

## 3. SGLang PRs after 6be0d75 relevant to DSv4.1 on ROCm (perf)

All OPEN unless stated; numbers are the authors' [FH: `debug/sglpr2/<n>.json`]. "DEP2" = DP2 attention + EP2 on 2x MI355X.

| PR | Title (short) | Switch | Reported effect | PD relevance |
|---|---|---|---|---|
| #51265 | DP prefill coalescer (1/5) | `--prefill-delayer-mode coalesce`; also fixes `SGLANG_ENABLE_DP_GATHER_FP8` on ROCm | c128 +2.5% / +2.2% | colocated scheduler; prefill-side DP balance idea applies to PD prefill [2H] |
| #51266 | DP pad rows out of aiter MoE (2/5) | `SGLANG_HIP_DP_FUSED_PAD_GATHER`, `SGLANG_HIP_DP_MASK_PAD_TOPK` | pad handling 26 -> 4.7 us/MoE layer (decode 64 rows/rank) | D with DPA |
| #51267 | FlyDSL mega-mHC boundary (3/5) | `SGLANG_HIP_DSV41_MEGA_MHC=1` | mHC seams 2.49 -> 1.29 ms/step decode; 16k prefill 406.2 -> 375.0 ms | P and D |
| #51268 | aiter opus sparse attention for V41_NEW layout (4/5) | `SGLANG_DSV4_KV_LAYOUT=v41_new SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp8` (+ aiter >= 581579ab5; rocm720 images ImportError) | decode sparse attn 4.10 -> 2.42 ms/step; 16k prefill 432.2 -> 406.6 ms; c256 +6.2% / +4.0% | P and D; **KV layout must match on both PD roles** (cookbook 3.4) |
| #51269 | routed MXFP8 DP gather (5/5) | `SGLANG_HIP_DP_ROUTED_MXFP8_GATHER[_PREFILL]` | decode step 46.5 -> 44.8 ms; c256 +2.0%, c128 +3.2%; with prefill path c256 +4.5% / +1.3% | D (and P with DPA) |
| #52769 | OPUS MXFP4 MQA logits, low-ratio prefill indexer | `SGLANG_HIP_FP4_INDEXER_OPUS_PREFILL=1` | c256 hicache 397,450 -> 410,744 (+3.3%) | P |
| #52770 | scheduler-side engram row staging on HIP | `SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING=1` | c256 hicache +1.3%; ~15 ms CPU per 16k extend, "should stay off for small" batches | P |
| #53023 | prefill small kernels (SwiGLU MXFP8, radix top-k, MXFP8 quant) | `SGLANG_HIP_SILU_MXFP8_FLYDSL`, `SGLANG_HIP_DSV41_RADIX_TOPK` | 16k prefill -2.5 ms; with #51268+#51269 c256 +0.95%, mean TTFT -19% | P |
| #53095 | fused MoE routing for verify 257-2048 rows | `SGLANG_OPT_HIP_FUSED_MOE_ROUTING=1` (needs aiter#8673 draft) | op -156 us/step at 384 rows; serving 0.999x (null) | D |
| #53097/#53098 | token-parallel prefill on gfx950 (+warm-up) | `SGLANG_DSV4_TOKEN_PARALLEL_PREFILL=1`, `..._DSPARK=1` (needs aiter#7444 side-loaded) | c1 TTFT 16K +0.96%/+0.73% (control), 32K -4.1/-4.8%, 64K -8.0/-7.1%; serving not measured; runs only on eager chunks > 16K context | P under pure TP |
| #49283/#49284/#49330 | Mega-mHC closed seams prefill / draft / decode+verify | - | not read | P/D |
| #48641 | exact decoder SWA tail in HIP BCG | default-on at head, threshold 2048 | TP4 random: out tok/s +0.7..+11.3%, TTFT mixed (+35% in one order) | P |
| #49563 | decoder tail graphs + any-context BCG on HIP | - | TP2 c32 agentic +0.8% / +0.4% | P |
| #51283 | shard HIP prefill indexer rows only where it pays (on #48152) | - | no serving A/B | P (prior AgentX A/B of #48152 null, `../dsv41_vllm_pd_20261119/research/sglang.md` 2.2) |
| #51140 | split-K Triton sparse decode, h_q<=16 | - | MI300X AgentX c32 +6.0% tput/GPU | D at high TP/few heads; gfx950 path unverified |
| #43480 | fuse wo_b GEMM + all-reduce via mori cco (gfx950) | opt-in | numbers not in excerpt | TP > 1 only |
| #44492 | MoRI EPv2 AsyncLL for TBO | - | not read | EP + TBO |
| #44265 | **MERGED 2026-11-21**: Mega-mHC prefill to aiter on gfx950 | `SGLANG_OPT_DSV41_MEGA_MHC_PREFILL=1` | prior note: mean TTFT -5.5% geomean 8k/2k TP4 (`sglang.md` 2.6) | P; not in our image |
| #44031 | FP8 unified KV for V4.1 ratio-1/2 layers + DSpark + PD + UMBP | `SGLANG_DSV4_UNIFIED_KV_FP8` | KV capacity +4.8..+7.4% vs paged FP8 | P and D (capacity) |

Combined (not additive-tested by the authors except #53023's "+0.95%" for three of them and #52769/#52770 on top of
some base) [FH]. Which of these the ~400k base in #52769 already includes is not stated in the body [FH: absence].

---

## 4. SGLang PRs after 6be0d75 relevant to PD (transport / scheduler / router)

| PR | State | Claim | Applies to MI355X DSv4.1 PD? |
|---|---|---|---|
| #50467 decode lane balance `--disaggregation-decode-lane-balance-margin` (default 3) | open | GB300 DEP16 c6600: 1/p90 TPOT +4.9%, tput -0.2% (prefill saturated); busiest/mean running 1.22 -> 1.16 | D with DPA, attn TP 1; our D is DPA4 so attn-TP 1 holds [2H] |
| #50895 stream first token with first decode output | merged 11-17 | p90 TPOT -3..-6%, tput flat | interactivity only |
| #51349 non-blocking DSpark PD-decode admission | open | -0.3% step at DEP4 (VR); ~1% expected at DEP32 | small at 4 ranks |
| #51415 router `--decode-dp-rank-policy`, least_tokens by expected KV | merged 11-19 | decode KV imbalance 1.0 vs 0.4 with old least_tokens (qualitative) | router-side; our router choice matters [2H] |
| #42163 Mooncake transfer queue sharding by room (SplitMix64) | open | single decode instance with attn TP>1: all rooms land on one queue/worker | body: "Mori uses `bootstrap_room % self._num_shards`, which has the same DP-residue problem; this PR does not touch them" -> **possible MoRI transfer serialization under DPA** [FH claim, effect on us unmeasured] |
| #43811 early KV chunk send `SGLANG_DISAGG_PREFILL_EARLY_SEND_KV=1` | open | "median delay of 0.08-4.4 s between batch GPU done and KV transfer enqueued" on prefill-saturated 1P1D | P-bound PD: directly relevant to TTFT; tput effect unknown |
| #52496 always poll finished transfers while prefill waits | open | removes `SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING`; today auto-off for spec decode and attn CP | our P runs DSpark -> the poll is currently off for us [2H from body] |
| #48205 just_in_time decode allocation | open | GLM-5.2: closes 0.12-0.36 s mean TTFT gap; 3.4-23x less decode KV reserved | KV capacity on D |
| #50213 `--prefill-cache-reserve` | open | GLM-5.3 TP2 B200 hit rate collapse 0.91 -> 0 at 64 sessions without it | agentic prefix-cache collapse on P [2H relevance] |
| #52815 MoRI whole-page transfer into fewer decode attn-TP ranks | open | 228 ms per 1,135 MB vs 153.6 ms TP4->TP4 (Muse Spark, gfx950) | only for P TP > D attn TP |
| #51401 restrict dst-state elision to DSA in NIXL/MoRI | open | correctness (missing state slice silently dropped) | MoRI PD correctness |
| #47462 MoriTransport refactor | merged 11-26 | refactor | - |
| #48382 pair MoRI DSA state across PP prefill stages | merged 2026-11-11T03:40Z (before 6be0d75, so in our image) | GLM-5.2 PP prefill | PP only |
| #51343 aux data memcpy | merged 11-20 | per-byte ctypes copy -> one memcpy | all backends |
| #50922 three-tier cache for PD (V4.1) | open | CUDA paged path; no speed claim | CUDA |
| #51960 cookbook: prevent HiCache on V4.1 PD decode | open | decode radix cache needs unified KV layout, V4.1 rejects it | D HiCache not supported |
| #45265 / #40874 encoder-only prefill for PD | open | GB300 +5.6% req/s at c160 (Mooncake only) | P-bound PD; not on MoRI |
| #51749 PD-prefill CP + BCG + bounded decoder replay | open | CUDA/humming | not ROCm |
| #53409 V4.1 PP PD prefill; #53254 replay text-only chunks with prefill CP | open | H20 TTFT -46.8% (#53254) | CUDA tested |
| #51758 / #50938 AMD_GEM custom KV pool for MoRI / Mooncake | open | fixes decode-rank death (KFD double count) | **ROCm PD stability; see 5** |

---

## 5. Known SGLang PD bottlenecks / bugs on ROCm (public)

1. KFD allocation limit double-counts NIC-pinned VRAM (amdgpu-dkms 6.18.4 .. >= 7.1.9; kernels without linux
   9131cc85d0de). With PD over MoRI "every decode rank dies with `Triton Error [HIP]: Code: 209` at the first request";
   "Models with small weights per GPU, such as DeepSeek-V4.1-Flash, hit this at any usual fraction"; needs
   ROCm/mori#1051 + #51758, or Mooncake#5583/5584/5587 + #50938 [FH: `debug/sglpr2/51758.json`, `debug/sglpr/50938.body.txt`].
   Our PD-A ran, so either our node's driver is outside that range or our mem-fraction keeps the registration small
   [2H; check `dkms status`/`/sys/module/amdgpu/version` on the node and PD-A's mem-fraction].
2. HIP breakable prefill graph + decoder SWA bounded replay crashes (#51277, #49563, #48148) [FH].
3. DP-gather FP8 crash for V4.1 on HIP (#51209) and `SGLANG_ENABLE_DP_GATHER_FP8` CUDA-only JIT on ROCm (fixed inside #51265) [FH].
4. MoRI/NIXL silently drop state entries with zero dst length (#51401) [FH].
5. MoRI transfer-queue shard by `bootstrap_room % num_shards` shares the DP-residue problem (#42163 body) [FH claim].
6. HiCache "has not been validated on ROCm for this model" (cookbook; search summary of docs.sglang.io 11-25) [2H];
   yet AMD's own #52769/#52770 measure "hicache" at c256 on MI355X [FH] -> validated by authors, not by cookbook.
7. rocm720 image flavours lack the aiter commits for `v41_new` opus sparse attention (ImportError) (#51268) [FH].
8. MoRI EP accuracy issue on DeepSeek-R1 at c64 (GSM8K ~80% vs 94%) reported by SemiAnalysis Aug 2026 [2H: search summary].

---

## 6. Cross-check with prior notes

- `../dsv41_vllm_pd_20261119/research/sglang.md` (11-19): its decision summary, MI355X numbers (#5034), tracker #49327
  gains and PD facts remain consistent with what I read. Updates since: #44265 merged 11-21; #40333 merged 11-16
  (NVIDIA CP+BCG PD); #49066-#49069 merged 11-18/19 (Hopper indexer); #50895, #51415, #51343 merged; tracker #49327
  unchanged since 2026-11-18T05:23Z [FH: `debug/sglpr2/iss49327_now.txt`]. #44031 still open (updated 11-12).
- Cookbook PR #52053 (`sglang_cookbook_dsv41_pr52053.mdx`, open): MI355X agentic section 3.6 is colocated only; best
  high-concurrency shape "DP4 + EP4, c256" uses `SGLANG_DP_SHARED_EXPERT_LOCAL=1`, `--prefill-decode-interval 40`,
  `--chunked-prefill-size 65536`, `--max-running-requests 256`, `--cuda-graph-max-bs-decode 128`,
  `--prefill-delayer-token-usage-low-watermark 0.85`, `--swa-prefix-tails 12288`, `--schedule-policy shortest-prefill-first`,
  engram per_node, `sgl-router --policy cache_aware --dp-aware` with KV events [FH: mdx lines ~330-370]. It says
  "none adds a HiCache tier" for these recipes. It contains no MI355X PD recipe; 3.4 PD text is generic (SM100 wording).
- #51960 says V4.1 decode radix cache requires unified KV layout which V4.1 rejects -> decode-side prefix cache is not
  available on stock SGLang for V4.1 PD [FH body]; vLLM's llying PD (decode prefix retention) may differ [2H, not checked].

---

## 7. Open questions (with the measurement that would answer them)

1. Is #52769's "397,450 -> 410,744 tok/s" the AgentX total tok/s/GPU over 3600 s, and on which base commit / PR
   stack? -> ask the author or reproduce: DEP2 on 2 GPUs, c256, HiCache, with #51265-#51269 + #52769 cherry-picked,
   FAST-1200 screen, compare to #5034 DP4+EP4 c256 (250k).
2. Does a colocated DEP2 x4 (four 2-GPU instances behind a cache-aware router) beat our 8-GPU PD-A per GPU on AgentX?
   (H20 blog found colocated > PD per GPU at small scale.) -> one screen run.
3. Is MoRI transfer serialization (#42163's DP-residue note) active in PD-A? -> count distinct transfer-queue workers
   in use / per-queue backlog on the P side during PD-A; or A/B MoRI vs Mooncake.
4. Is PD-A really P-bound? -> per llm-pd-bottleneck-finder: P waiting-queue depth vs D waiting/prealloc queue over the
   run (H20 blog used exactly this: median prefill queue 15 -> 0, decode queue 0).
5. Would 2x (P DEP2) + 1x (D DEP4) (DeepSeek "smallest prefill EP") outperform P DPA4/EP4? -> screen run.
6. (Answered) 6be0d75 allows DSpark PD over MoRI (`deepseek_v4_hook.py:452`). Still open: does prefill CP
   (`--enable-prefill-cp --cp-strategy interleave`, the H20/H200 blogs' biggest prefill lever) work on the HIP backend
   in 6be0d75? #43465 (AMD prefill CP, open) suggests not upstream yet -> grep the HIP radix backend for CP support or
   try a P-only startup.
7. Where is AMD's "optimistic prefill with request-owned speculative KV" (V4-Pro, -27.7% P90 TTFT)? Not found in
   public sglang PRs by keyword -> search AMD branches (`amd/deepseek_v4`) or ask the MoRI team.
8. Driver range for the KFD double-count bug on crusoe nodes -> read amdgpu version on the node (read-only).

## Sources (URLs)
- https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization
- https://www.lmsys.org/blog/2026-11-19-deepseek-v41-h20
- https://www.lmsys.org/blog/2026-10-24-dsv41-deepinfer/
- https://www.lmsys.org/blog/2026-05-28-mori/ (search summary only)
- https://www.lmsys.org/blog/2025-05-05-large-scale-ep/ (search summary only)
- https://www.amd.com/en/developer/resources/technical-articles/2026/mori-umbp-empowers-amd-instinct-gpus.html
- https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md
- https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1 (search summary only)
- https://docs.nvidia.com/dynamo/v1.6.1/recipes/deepseek-v4-1-flash (search summary only)
- https://github.com/SemiAnalysisAI/InferenceX/pull/5034, /pull/4180 (search summary), /pull/5189, /pull/5169
- https://github.com/sgl-project/sglang/pull/<n> for every PR number above
- https://inferencex.semianalysis.com/blog/mi355x-deepseek-v4-pro-sglang-110x-in-26-days (fetched, not read)
