# Decode layout: DP-attention (DPA4) vs decode context parallel (DCP4)

## Purpose

This is a **direction** node (parent of a small branch): which parallel layout to give the **decode leg** of a
PD-disaggregated deployment of an MLA model with a DSA-style sparse-attention indexer and MTP (EAGLE) speculation,
when the decode owns 4 GPUs:

- **DPA4** = decode `--tp-size 4 --dp-size 4 --enable-dp-attention` (attention data-parallel: 4 independent batches,
  attn_tp 1; MoE EP1 here), each request lives on one DP rank.
- **DCP4** = decode `--tp-size 4 --ep-size 4 --dcp-size 4`, no DP attention (one batch; attention TP 4 with the latent
  KV striped over the 4 ranks by token slot: rank r owns slot s iff s % 4 == r), each request lives on all 4 ranks.

Bottleneck it applies to: a decode leg that is either **KV-capacity bound** (DCP's promise: one shared KV pool,
no DP imbalance, attention weights split 4 ways) or **step-time bound** (DPA's strength: no per-layer attention
collectives, no replicated indexer work). Transferability: **[layout:DCP]** (MLA, or GQA with kv_heads < attn_TP; engine support required; the GLM-5.2
numbers are MLA, with DSA indexer and MTP for the specific overheads; see handbook `references/model-intake.md` I9);
the decision method is [agnostic].

Takeaway for a new model: **on GLM-5.2 under PD, DPA4 beat DCP4 in every matched comparison** (cross-node same
stack 26,321 vs 25,197 at C56; with a PP4 prefill 34,288 vs 31,076 at C80, a bundle that also changed decode mem 0.88 -> 0.95, graph max 96 -> 64
and dropped the empty_cache patch; same-node teammate kit 34,509 vs 25,941
at C80). Context parallel on the decode is a **capacity** lever, not a **speed** lever, and on this model in PD it
delivered neither: (1) the DCP4 decode step was ~30 % slower at equal load (second-hand: fixed-N A/B 55.5 vs
41.9 ms at N = 24, ~180K context, and a teammate's 92 vs 71 ms at 52 running); (2) it held *less* KV than DPA4, not more, because the DSA index-K cache (and other auxiliary
buffers) is replicated on every DCP rank; (3) in PD the decode radix cache is off (every turn re-sends the full
prefix KV), so DCP's big aggregated-mode win (3.1x KV -> 93 % prefix hit -> 5x throughput) has no counterpart.
Before trying DCP on a new model: measure decode KV usage and prealloc waits at the target concurrency, write the
per-token memory account (sharded vs replicated per rank), and run a fixed-batch step-time A/B. Choose by **decode
output rate** (running x accept / step) and the end-to-end score at each layout's best concurrency, **not by TPOT**
(DCP can show the better per-request TPOT while decoding half as many requests).

## Tree position

- Parent handoff: `decode` — Decode leg (ancestors: `decode` -> `root`).
- Child handoffs:
  - `dcp-on-pd-enablement` — Porting DCP to a new DSA/MLA model under PD (checklist).
  - `dcp-step-levers` — DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a).
- Sub-items covered inline (section "Sub-items" below): `dcp-memory-overheads` (DCP memory overheads and OOR aborts,
  pitfall), `dp2-dcp2-hybrid` (DP2 x DCP2 hybrid decode, rejected).
- Cross-links (edges): `history -> case-dcp-decode-leg` (the campaign narrative, 2026-10-21..23),
  `measured-by -> matched-load-step-time` (the comparison method), `depends-on -> context-resend-decode-radix`
  (why DCP capacity does not turn into prefix hits in PD), `related -> dcp-pack-fix` (the prefill-side transfer fix
  DCP needed before any fair comparison), `related -> dcp-fanout-rails` (the 1 prefill rank -> 4 decode ranks RDMA
  fan-out). Inline sub-node edges: `dcp-memory-overheads` `related -> hsa-oor-headroom`; `dp2-dcp2-hybrid`
  `related -> gpu-fault-localization`.

## How to run

Treat the layout choice as a measured decision on the decode leg only: keep the prefill leg, the router and the
client fixed, establish the bottleneck first, predict both layouts' KV capacity on paper, compare step time at a
fixed batch and context, and only then run end-to-end A/Bs on the identical stack. A DCP trial is costly (engine
port, transfer fixes, memory probing: days on GLM-5.2), so start with the cheap desk analysis of step 0 (detailed in
"Open directions"). `items/command` holds the pre-check, memory-account greps, both decode launches and the
comparison reads. The guide is a suggested order, not a gate: when an early step clearly rules DCP out, the later
ones are usually not worth the GPU time; skip or reorder steps when your evidence already answers them.

### Decision guide

| Step | What to do | Measurement | Rule | GLM-5.2 outcome |
|---|---|---|---|---|
| 0 | Desk analysis before any GPU run | read the KV-pool / pool-planner / PD-hook code paths, search upstream PRs, read existing decode logs (see "Open directions") | if the paper account shows no capacity gain and the decode is not KV-bound, a DCP run is unlikely to pay | not done up front on GLM-5.2; the replicated index-K was found after the runs |
| 1 | Is the decode KV-capacity bound at the target concurrency? | decode token usage over time, prealloc / transfer-in queue, admission queue vs running cap | DCP is only a candidate if KV usage sits >= ~0.9 for a large share of the run AND requests wait for decode KV | PD C40: DCP4 KV usage 0.43-0.47 (not binding); C80 teammate kit 96-99 % (binding) |
| 2 | Will the capacity actually go to prefix hits? | is the decode radix cache on in PD? (`--disaggregation-decode-enable-radix-cache`) | if decode radix is off, extra KV only holds more running requests; it does not cut prefill | radix off in the PD decode (default off; stock SGLang v0.5.19/v0.5.21 rejects it with speculative decoding; the v0.5.22-based image and upstream main after sglang #40857, merged 2026-10-14, accept EAGLE; see `context-resend-decode-radix`): no hit gain on our images; upstream main also allows decode radix under DCP since sglang #40263, so on a current base re-check whether DCP capacity can turn into decode prefix hits (not tested here) |
| 3 | Per-token memory account per rank, both layouts | bytes/token of every per-token buffer (latent, indexer K, draft KV), marked sharded vs replicated; weights, graphs, comm buffers | predict max_total_num_tokens for both; expect DCP to win on paper before investing | DCP4 56,016 B/row/rank vs 47,700 (index-K replicated x4); DCP had *less* KV (see Result) |
| 4 | Fixed-batch step-time A/B | decode step ms at the same N and context (graph mode), per-category kernel trace per arm | DCP output rate (N x accept / step) should reach DPA's (or a capacity gain must offset it) | DCP4 55.5 vs DPA4 41.9 ms at N = 24, ~180K (+32 %) |
| 5 | Enable DCP under PD if the engine does not support it | child `dcp-on-pd-enablement` | correctness gates (eager -> graph -> concurrent, sim off) before any perf | upstream rejects DSA DCP + PD; local port passed 5-request gates; 40-concurrent check never run |
| 6 | Fix the transfer path | KV transfer latency p50/p90, prefill send-stage histograms, per-call pack time | transfer p50 within ~1 s of the DPA stack before judging the decode | needed `dcp-pack-fix` + `dcp-fanout-rails`: transfer p50 21.3 s -> 0.88 s |
| 7 | Tune the DCP step | child `dcp-step-levers` (custom AR, q-rep, split indexer, a2a) | each lever one at a time on a fixed-batch decodebench | -3.5..-9.2 ms/step each; did not close the gap |
| 8 | Fix DCP memory overheads | inline `dcp-memory-overheads` (empty_cache patch, graph set, index-K sharding) | mem fraction only as high as the runtime headroom allows | mem 0.85 -> 0.88 with empty_cache: 25,941 -> 27,685 (teammate kit) |
| 9 | Final end-to-end A/B on the identical stack | AgentX score, qps, TPOT, TTFT, decode step p50, running, at each layout's best concurrency | keep the layout with the higher score; re-run the incumbent on the new stack | DPA4 kept (+4.5 % C56, +10.3 % C80) |

### Children: headline results

| Child | What it is | Headline (GLM-5.2) | Status |
|---|---|---|---|
| `dcp-on-pd-enablement` | how DCP was made to work under PD for an MLA/DSA + MTP model (guards, relayout of sharded draft KV, tests, gate ladder) | PD DCP4 decode correctness gate PASS eager (pdBe-r1) and graph (pdBe-r5g, 5 requests, sim off); upstream ROCm main with `--dcp-size 4` crashed or garbled | method; 40-concurrent sim-off check open |
| `dcp-step-levers` | per-step levers of the DCP decode | fixed-batch step at ~200K, N = 32: 72.4-72.5 -> 63.3 ms (-12.6 %) with split indexer + Triton radix merge; custom AR -3.5..-3.9 ms/step (costs ~14 GiB/GPU KV budget); kv_b BF16 q-rep -1.6..-1.7 ms | kept (inside DCP); none closed the gap to DPA4 |

Apply order if DCP is pursued on a new model: enablement -> transfer (pack fix, fan-out rails) -> step levers ->
memory overheads -> matched-load and end-to-end A/B vs the DP-attention layout on the identical stack.

### Knobs (as run; SGLang v0.5.22-based branch, see Environment)

DPA4 decode (kept): `--tp-size 4 --ep-size 1 --dp-size 4 --enable-dp-attention --mem-fraction-static 0.95
--max-running-requests 96 --cuda-graph-max-bs-decode 64`, EAGLE 5/1/6, `index_share_for_mtp_iteration` true, triton
DSA backends, custom AR on + `--enable-aiter-allreduce-fusion`; router DP-rank affinity on.

DCP4 decode (rejected): `--tp-size 4 --ep-size 4 --dcp-size 4` (no `--enable-dp-attention`; attn_tp % dcp must be 0),
`--mem-fraction-static 0.85` (0.88 only with the empty_cache patch), `--max-running-requests 96..128` (128 in
dcpx10-12),
`--cuda-graph-max-bs-decode 96 --cuda-graph-bs-decode 1 2 4 8 12 16 24 32 40 48 64 80 96`, env
`SGLANG_DSA_DCP_KEEP_KV_B_BF16=1 SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1 SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1`, custom AR
on; router DP-rank affinity off (`INFERA_PD_DP_RANK_AFFINITY=false`); prefill unchanged except the transfer patches.
Both cross-node arms also ran `--enable-fused-qk-norm-rope`, `--chunked-prefill-size 32768` and
`SGLANG_OPT_USE_TOPK_V2=false` on the decode (dryrun of dpax1 / dcpx11).

`items/command` shows both decode launches, the comparison reads (decode output rate, step p50 by running bucket, KV
usage, transfer histograms) and the fixed-N decodebench pattern.

Decision rule: keep DCP only if, on the identical stack, its end-to-end score at its best concurrency beats DPA's
by more than the run-to-run spread (~3 %), with decode output rate (tok/ms per decode GPU group) moving the same way.

## Result

All end-to-end runs: GLM-5.2-MXFP4, AgentX closed loop, 1P1D with 4 prefill + 4 decode GPUs, score = total output
tok/s / 8 GPUs ("tok/s/chip"), simulated acceptance 3.61 (`SGLANG_SIMULATE_ACC_LEN`) — **timing only, no correctness
claim**. Single runs unless stated; closed-loop run-to-run spread ~3 %.

### Layout A/B (DPA4 = reference unless stated)

| Campaign / label | Shape | Conc | DPA4 | DCP4 | Delta (DCP vs DPA) | TPOT DPA / DCP ms | Date | Status | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| same-node r-series: non-DCP PD baseline e2g A2 vs pdBeperf-r4 A2 (best DCP) | same node, P TP4+DPA4, D DPA4 vs DCP4 | C40 | 22,114 | 18,321 | -17.2 % | 12.1 / 19.7 | 2026-10-21 | rejected | experiment; baseline from an earlier v0.5.21 pack-up, r4 had debug agent on |
| same-node r5b A1 (r4 + kv_b BF16 + split Triton + debug agent off, other node/driver) | same | C40 | 22,114 | 19,400 (A1, not scored A2) | -12.3 % | 12.1 / 17.3 | 2026-10-22 | rejected | experiment, confounded |
| decode output rate (running x accept / step), same 4 decode GPUs | same | C40 | ~1.25 tok/ms | r4 ~1.11 / r5b ~1.14 tok/ms | -9..-11 % | — | 2026-10-22 | info | experiment (decode_stats means) |
| cross-node dcpx6 (g3x1 = cross-node DPA4 best, decode-only swap, before transfer fixes) | `<prefill-node>` -> `<decode-node>`, P TP4/DPA4 | C56 | 25,524 (g3x1 A1) | 19,691 (A1) | -22.9 % | 15.9 / 15.6 | 2026-10-22 | void as layout verdict (transfer-bound: KV transfer p50 21.3 s vs 1.0 s) | experiment |
| cross-node dcpx11 vs dpax1 (same image/overlay/prefill/rails after the pack fix; dpax1 = DPA4 control) | same | C56 | 26,321 | 25,197 | -4.3 % (DPA +4.5 %) | 16.7 / 18.4 | 2026-10-22 (dpax1) / 10-22..23 (dcpx11) | DPA4 kept | experiment, one A1 each |
| other DCP4 variants on the same fixed stack: dcpx10 (graph max bs 128, mem 0.85) / dcpx12 (dcpx11 + mem 0.87) | same | C56 | 26,321 | 24,753 / 24,651 | -6.0 % / -6.3 % | 16.7 / 17.7, 18.3 | 2026-10-22..23 | rejected | experiment, one A1 each; all three DCP4 variants (24,651-25,197) below dpax1 |
| PP4 prefill: ppdc1 / ppdc3 (DCP4 at C56) | P PP4 x TP1, D DCP4 | C56 | — | 27,426 / 27,457 | — | — / 19.3, 19.4 | 2026-10-23 | info | experiment |
| PP4 prefill: ppdc2 (DCP4 at C64, C72) | same | C64 / C72 | — | 29,817 / 31,128 | — | — / 21.2, 22.5 | 2026-10-23 | info (DCP best) | experiment |
| **PP4 prefill: ppda1 vs ppdc4** (only the decode leg switched back) | P PP4 x TP1 | **C80** | **34,288** | **31,076** | **-9.4 % (DPA +10.3 %)** | 20.0 / 23.5 | 2026-10-23 | **DPA4 kept** | experiment, one A1 each; DCP mem 0.88 vs DPA 0.95 differ too |
| teammate-kit same-node S1 vs S2 | P PP4 x TP1, D DPA4 vs DCP4 (mem 0.85) | C80, 1800 s | 34,509 | 25,941 | -24.8 % | 18.3 / 20.3 (TTFT 5.5 / 17.7 s) | 2026-10-22 | rejected | experiment, different nodes per stage |
| teammate-kit S2n (S2 + decode mem 0.88 + empty_cache patch) | same | C80 | 34,509 (S1) | 27,685 | -19.8 % | — | 2026-10-23 | rejected | experiment |
| teammate plan A (pack fix + empty_cache + cap 128 + split indexer) vs teammate PP4+DPA4 | 4+4 two nodes | C80 | 37,310 | 30,903 | -17.2 % | — | 2026-10-23 | rejected | second-hand (teammate); GSM8K 0.9712 / 0.9697, accept 4.53 |

### Step time at equal load (the speed half of the verdict)

| Measurement | DPA4 | DCP4 | Delta | Evidence |
|---|---|---|---|---|
| Fixed-N graph-mode A/B (mixed server, not PD), N = 24, ~180K context | 41.9 ms, 2,056 out tok/s (514 per GPU) | 55.5 ms, 1,584 (396 per GPU) | step +32 % | second-hand inside our analysis (quoted from another pack-up) |
| Teammate 4+4 C80 at 52 running | 71 ms | 92 ms | +30 % | second-hand (teammate) |
| PD step p50 by running bucket (DCP4 S2): 1-8 / 9-16 / 17-24 / 25-32 / 33-40 / 41-64 | S1 DPA4 per DP rank 1-8 / 9-16 / 17-24: 42.8 / 67.3 / 72.4 ms | 28.4 / 44.6 / 52.6 / 63.1 / 71.5 / 78.9 ms | not directly comparable (per-DP vs global running) | second-hand inside our analysis |
| DCP4 step growth with context at N = 24 | — | +13 % from 34K to 131K | — | same |
| Cross-node dcpx6 vs g3x1, 15 min decode_stats | 54.1 ms/step at 6.08 running per DP (24.3 total), 72.7 tok/s/request, 1,658 tok/s total | 42.0 ms/step at 12.74 running, 100.1 tok/s/request, 1,007 tok/s total | DCP faster per request, -39 % total output | experiment (transfer-starved DCP) |

### Capacity (the capacity half of the verdict)

| Measurement | DPA4 | DCP4 | Evidence |
|---|---|---|---|
| Decode KV tokens, cross-node v0522 stack | 3.04M per DP rank x 4 = 12.2M at mem 0.95 | 2.22M x 4 ranks = 8.87M at 0.85; 9.26M at 0.87; 2,365,184 x 4 = 9,460,736 at 0.88 (empty_cache patch) | experiment |
| Teammate memory account at mem 0.92 | 12.0M | 4 x 2.82M = 11.28M (-6 %); slot 52.2 KB vs 44.4 KB; weights -19.9 GB | second-hand (teammate) |
| Pool bytes per token per rank | 47,700 B = 78 x 576 + 21 x 132 | 56,016 B = 78 x 576 + 4 x 21 x 132 (index-K replicated) | code read, matches logs to < 5 B/row |
| Decode weights per GPU | 119.82 GB | 102.23 GB (-17.59 GB: attention projections split over attn_tp 4) | experiment + code read |
| PD decode KV usage, DCP4, C40 | — | 0.43-0.47 (not binding); transfers in flight in 71 % of decode lines at C40, 89.9 % at C52 | experiment |
| S2 (DCP4, C80) admission | S1 TTFT mean 5.50 s | mean running 30.8 vs cap 96, admission queue mean 12.8 / max 56, TTFT mean 17.69 s; cause not measured | second-hand inside our analysis |

### Where DCP did win: aggregated (non-PD) serving

| Run | Reference | Value | Delta | Evidence |
|---|---|---|---|---|
| one 4-GPU mixed server, AgentX c40, TP4/EP4 + DCP4 vs TP4/EP4 no DCP | 5,130 tok/s/GPU (TTFT mean 136.55 s, prefix hit 26.8 %, KV 99 %) | 26,277 (TTFT 1.30 s, TPOT 36.9 ms, hit 93.3 %) | +412 % | experiment, single runs, different node with SDMA off |
| KV capacity max_total_num_tokens | 2,860,224 | 8,894,208 | 3.1x | experiment |
| same at c48, max-running 96 | — | 13,012 (hit 79.1 %, KV 99 %) | — | experiment |

Mixed scores are total / 4 GPUs and are **not comparable** to the PD / 8 numbers. The mechanism (bigger pool ->
prefix hit 93.3 % vs 26.8 % -> less prefill recompute) only exists where the radix cache holds prefixes; the PD
decode leg runs with it off.

Noise band / replicates: every row is one run; closed-loop scores varied ~3 % run to run and the ISL mix drifts; the
C56 cross-node DCP vs DPA gap (4.3 % for the best DCP4 variant, 6.0-6.3 % for the other two) is just above that
band, the C80 gaps (9-25 %) are well above it.

## Environment

Placeholder form; details in `items/env/environment.md`.
- Hardware: 8 x AMD Instinct MI355X (gfx950) per node. Cross-node runs: prefill GPUs 0-3 on `<prefill-node>`, decode
  GPUs 0-3 on `<decode-node>`, KV over Mooncake RDMA on 4 rails (one NIC per GPU). Same-node runs (r-series,
  teammate kit): prefill GPUs 0-3 and decode GPUs 4-7 of one node, Mooncake over XGMI (HIP IPC).
- `${IMAGE}` = SGLang v0.5.22-based ROCm image (upstream `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261020`) with
  Mooncake rebuilt from `faae8dd4` + Mooncake PR #4340 (+ dest-local-rail / pinned-HCA patches for cross-node);
  SGLang source mounted over the image: main `fda84f80b7` + PR #44322 + local DCP-PD commits, head `93034eba91` on
  both legs (r4: `ae529c96bf`). sglang 0.5.22.dev20261020, aiter 0.1.25.dev178, triton 3.7.0, torch 2.9.1+rocm7.2.0,
  ROCm 7.2.0. Earlier DPA4 references (g3x1, e2g) ran the SGLang v0.5.21-based image.
- Model `${MODEL_DIR}` = GLM-5.2-MXFP4 (78 MLA layers, kv_lora 512 + rope 64 latent stored fp8 = 576 B/layer/token;
  DSA indexer 21 full layers x 132 B; 1 NextN draft layer).
- Workload: AgentX closed loop, 3600 s (teammate kit 1800 s), 10 warm-up requests per lane; r-series client
  InferenceX `918524ff`, aiperf 0.12.0.

## Watch out

- **Simulated acceptance (3.61) waives correctness** in every perf row. The DCP4 PD decode has only 5-request sim-off
  gates; a 40-concurrent sim-off check in graph mode was never run. DP2 x DCP2 garbled under concurrency.
- **Not one-variable comparisons at the leg level**: DCP ran mem 0.85/0.88 vs DPA 0.95, different graph sets and
  max-running, router affinity off vs on, EP4 vs EP1 MoE. The same-node r-series baseline is from an older image.
- **TPOT misleads in a closed loop**: cross-node dcpx6 had the *lower* TPOT (15.6 vs 15.9 ms) and the higher
  per-request speed, yet 22.9 % less score, because fewer requests reached the decode. Compare decode output rate and
  score; bin step time by running count (`matched-load-step-time`).
- **Fix the transfer first**: under DCP every prefill rank sends each request to all 4 decode ranks; the stock pack
  and the constant transfer-queue shard made KV transfer p50 21.3 s. Any layout verdict before `dcp-pack-fix` is void.
- **Re-run the incumbent on the new stack**: the transfer fixes and image change also moved the DPA4 number
  (g3x1 25,524 on v0.5.21 -> dpax1 26,321 on v0522, +3.1 %, several changes mixed).
- **Capacity is not what the layout name promises**: replicated index-K (~17 GiB/GPU), draft KV over-charged x4 in
  the pool planner (3.57 GiB budgeted, never allocated), custom AR buffers ~14 GiB/GPU, graph page tables sized for
  1M context. Write the per-token account before predicting a gain.
- **Mem fraction on DCP**: 0.87-0.92 aborted with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` minutes into load (never a
  torch OOM) until the all-rank empty_cache patch; free memory after init is not runtime headroom.
- **Second-hand numbers**: the teammate's plan-A row, equal-load step (92 vs 71 ms), memory account (11.28M vs 12.0M)
  and burst-OOM finding, and the fixed-N A/B (55.5 vs 41.9 ms, quoted in our analysis from another pack-up) are
  second-hand. S1/S2/S2n are our own runs of the teammate's config. No matched-load DPA4 vs DCP4 kernel trace exists
  from our own runs (attempted, lost to a node failure).
- **Open**: why the DCP4 step is slower at equal load (per-category breakdown of both arms at matched N and context
  not done; DCP-only trace: RCCL 17.8, indexer logits 15.6 of 70.6 ms); MoE EP1 vs EP4 under DCP end to end; index-K
  sharding (~17 GiB/GPU estimate) never built; cause of the S2 admission backlog; no-wait pack correctness under PP.

## Open directions

The GLM-5.2 verdict (DPA4 > DCP4) is a prior, not a rule. Not tried or not isolated here:
- Why the DCP4 step is ~30 % slower: the matched-load DPA4 vs DCP4 per-category trace (N = 16/24, ~180K) was lost to a
  node failure; MoE EP1 vs EP4 under DCP never isolated; every leg-level A/B also moved mem fraction, graph set, router affinity.
- Capacity levers never built or run: index-K sharding (sglang #42618 style; that PR closed unmerged 2026-10-27; ~17 GiB/GPU estimate; teammate estimate
  +~11-18 % decode KV), the draft-KV x4 over-charge in the pool planner (~3.57 GiB), custom AR buffers (~14 GiB/GPU).
- Decode radix under DCP on a current base (sglang #40263, #40857): not tested; the 40-concurrent sim-off DCP gate is open.
- Cause of the S2 admission backlog (running 30.8 vs cap 96) is unmeasured; the DP2 x DCP2 garbling is unbisected.

When the conclusion could flip (inference, untested): the decode is measured KV-bound at the target concurrency AND
the model has no large replicated per-token auxiliary cache (or index-K is sharded); the PD decode keeps prefixes
(decode radix on), so capacity becomes prefix hits as in the aggregated +412 % run; much longer contexts, where the
striped latent read dominates the step; or an engine whose DCP step adds less per-layer collective and indexer work.

If this lever stalls, consider structural options instead: `shape-pd-ratio-instances` / `deployment-shape` (more
decode GPUs or instances), `context-resend-decode-radix` (decode prefix reuse), `decode-kv-capacity` and
`decode-mem-fraction` (capacity inside DPA), `decode-step-anatomy` (where the DPA step goes), `hicache`.

Cheap analysis before a GPU run on a new model (open with LSP/serena on the engine source):
- Code: the KV pool (`memory_pool.py`, how `index_buf_size` is sized under `dcp_replicated`), the pool planner
  (`pool_configurator.py`, draft pool charge), `pd_disaggregation_hook.py` (decode radix off in PD); list each
  per-token buffer as sharded or replicated and write max_total_num_tokens for both layouts.
- Upstream: `gh search prs` / issues for DCP + PD + the attention backend; GLM-5.2 examples: sglang #42618 (index-K
  sharding; closed unmerged 2026-10-27, gh checked 2026-10-29: treat as a design reference, not an upstream path),
  #40263 / #40857 (decode radix with DCP / EAGLE), #44322 (DCP base used here; merged to main 2026-10-28, DCP+PD still
  needs #46824 / #46826, both open on 2026-10-29).
- Logs/metrics from the existing DPA run: decode token usage and prealloc / transfer-in queue over time, step p50 by
  running bucket, startup `max_total_num_tokens` and post-capture free memory.
- Decisive vs unnecessary: if the paper account gives DCP no more tokens and the DPA decode is not KV-bound, the end-to-end
  A/B is unlikely to pay (GLM-5.2 case); if DCP wins on paper and the DPA decode sits >= ~0.9 KV with prealloc waits,
  a fixed-N step A/B with one trace per arm is the discriminating experiment.

## Mechanism (evidenced)

- Decode radix off in PD: code read (`pd_disaggregation_hook` turns decode radix off; decode_prefix_len 0), so every
  turn re-sends the full prefix KV and a larger decode pool only holds running x context.
- Index-K replicated per DCP rank: code read of the KV pool (index buffer sized for all logical tokens on every rank)
  and the pool configurator charges it per rank; the byte formula matched the startup logs.
- Attention weight saving under DCP: code read (q_b / kv_b column-parallel, o_proj row-parallel over attn_tp; BF16
  in this checkpoint) explains ~16.2 GiB of the measured 17.59 GB; ~1.4 GiB unexplained.
- Why the DCP step is ~30 % slower at equal load: **not established** (only DCP-side traces; added per-layer
  collectives and replicated indexer work are the measured large categories of the DCP step, see `dcp-step-levers`).

## Sub-items

### dcp-memory-overheads — DCP memory overheads and OOR aborts (pitfall) [layout:DCP; GLM numbers MLA/DSA]

Cross-link: `related -> hsa-oor-headroom`.

| Item | Measurement | Evidence |
|---|---|---|
| Layout | latent KV striped by slot (s % W == r); DSA index-K (21 full layers) replicated on every rank; allocator page widened 64 -> 64 x W = 256; on HIP the MTP draft KV is sharded like the target | code read |
| Pool bytes/token/rank | 56,016 B (DCP4) vs 47,700 B (no DCP), +17.4 %; replicated index-K = 4 x 21 x 132 = 11,088 B/row = 19.8 % of the pool, ~22.9 GiB/GPU of which ~17.2 GiB is the replicated part | code read + startup logs (< 5 B/row) |
| Index-K sharding option | sglang #42618 style (stripe index-K, per-rank indexer + top-k exchange): ~8.3 KB/token x 2.2M ~= 17 GiB saved; needs striped write sites, per-rank pool sizing, a new index-K pack kernel for the PD relayout, host-pool change for HiCache; PR had CHANGES_REQUESTED; ATOM shards index keys per DCP shard. Teammate estimate +~11-18 % decode KV | code read / estimate; not built |
| Draft KV over-charge | pool configurator charges the draft pool x4 under DCP: 1,728 B x 2,217,280 tokens = 3.57 GiB budgeted, never allocated (ends as headroom), ~4 % of slots (teammate figure) | code read + arithmetic (inference; predicted post-pool free 43.6 vs 43.69 GiB logged) |
| Custom AR buffers | 14.03 GiB/GPU, allocated before weight load and charged to the KV budget; AR off = KV +9.2 % (probe) — but custom AR is a -3.5..-3.9 ms/step lever (`dcp-step-levers`) | experiment (probe) |
| Graph page tables | each graph runner allocates [max_num_tokens, context_len + 10] int32; ~6.0 of 11.07 GiB graph memory; available after capture at mem 0.92: plain 8.93 GiB, graph bs [96] only 11.12, no draft-extend graph 12.34, max bs 64 11.98, `--context-length 262144` 15.06 (rejects 11.7 % of AgentX inputs), no graphs 19.94, custom AR off 9.13 | experiment (startup probes) + code read |
| Weight saving does not reach KV | DCP4 loads 17.59 GB/GPU less weight, but graphs + buffers outside the fraction ~13.4 GB at bs 64 / ~19.3 GB at bs 128 vs ~4.8 GB for DPA4; at mem 0.85 DCP 8,869,120 tokens vs DPA ~2.63M x 4 = ~10.5M | experiment |
| OOR aborts | cross-node dcpx3 (mem 0.92, 5.87 GB free after init) and dcpx4 (0.90, 11.11 GB) aborted 7 / 12 min into load with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` right after Triton DSA metadata kernels first loaded (0.01-0.67 GiB free); dcpx6 at 0.85 (24.12 GB free) clean. Teammate kit 0.87 / 0.88 / 0.92 all aborted under C80, one at 17 % KV usage | experiment |
| Root cause and fix | caching-allocator reserve grew +15-17 GiB above live tensors (eager-path full-width page table / indexer logits allocations); all-rank `torch.cuda.empty_cache()` when free < 6 GiB -> mem 0.88 completed at 27,685 (0.85: 25,941 / 25,433); 0.92 completed at 22,540 (slower, unexplained); see `allocator-empty-cache` | experiment |
| Burst prealloc OOM | single shared pool let a burst pre-allocate 52 waiting-transfer requests in 4-7 s (KV 0.16 -> 0.98), then OOR; graph capture at bs 256 OOM (indexer logits 6 GB); bound max-running to the graph cap | second-hand (teammate) |
| Capacity account (teammate, mem 0.92) | weights -19.9 GB but slot 52.2 vs 44.4 KB -> 4 x 2.82M = 11.28M vs DPA4 12.0M (-6 %); solving L + I = 44.4, L + 4I = 52.2 gives I ~2.6 KB replicated index-K/token (consistent with 21 x 132 = 2,772 B; our arithmetic); the earlier "+15-30 % effective capacity" estimate was wrong | second-hand (teammate) |
| Index-K transfer | replicated index-K rides the generic page-granular DSA state path (64-slot index page divides the 256-slot widened page); each decode rank receives the full index-K (4 copies per prefill GPU); proven on CPU (test T3) | code read + CPU test |

Lesson: under context parallel, list every per-token auxiliary cache (indexer keys, draft KV) and every comm/graph
buffer as sharded or replicated before predicting a capacity gain; probe startup memory per knob with a decode-only
server, and use free-after-capture plus steady-state VRAM sampling as the headroom guard.

### dp2-dcp2-hybrid — DP2 x DCP2 hybrid decode (rejected) [layout:DCP]

Cross-link: `related -> gpu-fault-localization`.

| Item | Result | Evidence |
|---|---|---|
| Valid layouts | DCP groups are contiguous slices of the TP group, so attn_tp % dcp == 0 is required; DP4/DCP4 (attn_tp 1) would put one DCP group across four DP replicas; no launch guard rejects it. DP1/DCP4 and DP2/DCP2 are consistent | code read; invalid layout not run |
| Decodebench DP2 + DCP2 (per DP at N/2) vs DCP4 at N | 34K: equal within 1 ms; 131K N = 16 / 24: 45.2 vs 48.1 ms, 56.0 vs 59.6 ms (-6 %) | experiment |
| Mixed AgentX c40 | thrashed: warm-up 221/444 after 2,404 s, prefill cached 64 % vs ~94 %, per-DP cache_hit_rate 0.0 (hypothesis: in-engine DP routing not prefix-aware) | experiment; hypothesis untested |
| PD E2 (DP2 x DCP2 decode, graph, sim off, 40 concurrent) | garbled 3/200, 13/240, 27/320 (eager 0/40); custom AR off crashed at graph capture (`hipErrorCapturedEvent`); not bisected | experiment; open |
| Bug chain (attn_tp > 1 + ROCm + MTP + DP padding), all fixed | (1) `padded()` did not pad a batch-major DSA triton prefill output (49 vs 50 rows) — D23, merged upstream as sglang #46424; (2) ROCm lacked the eager-IDLE indexer short circuit (CUDA-only guard) -> idle DP rank ran top-k on padded rows -> memory access fault — D27, sglang #46822 ready; (3) `_pad_inputs_to_size` extended `extend_seq_lens_cpu` in place, a list shared with pre-planned draft-extend metadata (q 42 vs 36 rows) -> MAF — D28, merged as sglang #45796; D26 suppresses an idle-rank DCP prepare warning. Async faults localized with `AMD_SERIALIZE_KERNEL=3` | experiment |

Lesson: a hybrid DP x CP layout needs a prefix-aware DP router and its own concurrent real-acceptance gate in graph
mode before perf work; padding helpers must never mutate shared metadata lists in place; audit CUDA-only guards on
ROCm. Crash fixes are not correctness fixes.

## Sources

- Decode-kernel handoff (2026-10-23): DPA4 vs DCP4 best configs and TPOT.
- Pack-up dcp4-pd (2026-10-22): README Headline, ANALYSIS §2-§4 and §7, notes §9 / §13 / §16, results RESULT §3 / §5 / §6,
  spec design perf_layouts / perf_knobs / indexer_shard_option / pd_dcp_dsa, answers dcp_q1_q2.
- Pack-up dcpx-xnode-dcp4decode (2026-10-22): README, notes §2 (memory).
- Pack-up dcpx-pack-fix-best (2026-10-23): README result table, opt.readme §4-§6, results summary.tsv, dryruns dpax1 / dcpx11.
- Pack-up ppdc-pp4-dcp4 (2026-10-23): results summary.tsv, opt.readme, harness config dcpx, ppdc1 decode memory.
- Pack-up ppda-pp4-dpa4-kf (2026-10-23): README, opt.readme (ppda1).
- Pack-up teammate-kit DCP S1-S3 (2026-10-22): README stage table. Pack-up dcp4-decode-gmu (2026-10-23): README,
  results RESULTS / memory_map.
- Analysis atom-dynamo-vs-sglang (2026-10-23): measured-gap section, REPORT §2.4 / §5.3.
- Teammate notes 2p1d-v0522 and dcp4-improve (2026-10-20..23); patch inventory 2026-10-27 (INDEX, PR status).
- v0.5.21 debug ledger (2026-10-22 / 23 entries).
