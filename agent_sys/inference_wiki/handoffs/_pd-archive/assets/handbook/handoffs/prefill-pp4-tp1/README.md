# PP4 x TP1 prefill instead of TP4/DP4-attention prefill

## Purpose

This branch covers one structural change to the prefill leg of a PD-disaggregated deployment, plus the knobs and
pitfalls that came with it. The 4-GPU prefill instance was switched from TP4 with DP4 attention (DPA, one KV pool
and one scheduler per rank, plus OffloaderV2 weight offload) to a single pipeline-parallel instance: TP1 x PP4,
stage k on GPU k, layer partition 20/20/20/18, chunk and max-prefill-tokens 8192.

When it applies: the prefill is **queue-bound** under a long-context agentic load. The tell is a prefill queue time
in seconds while the decode still has slack, together with uneven per-rank load on a DP-attention prefill. On GLM-5.2
the TP4/DPA prefill had a prefill queue p90 of 13.74 s (dcpx11) and 15.85 s (dpax1) at C56. With PP4 at the same
concurrency it was 0.14 s (ppdc1). The PP4 prefill became the base of every later stack, from the 37.4k reproduction
of a teammate's 4+4 kit to the 48.2k best stack.

Transferability: **[agnostic mechanism; evidence only vs an imbalanced DP-attention prefill]** PP4 x TP1 removed DPA
rank-imbalance queueing (p90 13.7-15.9 s -> 0.14 s). PP vs a plain-TP prefill was never measured: an A/B lever when
prefill_queue binds, not a default. This covers the decision and the measurement method; the integration
pitfalls are **[agnostic SGLang PP]**; the layer partition and memory numbers are GLM-5.2-specific.

Takeaway for a new model:
- If the DP-attention prefill queues while ranks are unevenly loaded, try one TP1 x PPn instance over the same GPUs
  before you tune the router. The PP instance serves every request on all stages, so there is no per-rank routing
  imbalance (inference from the queue collapse; the imbalance term was never isolated from the other bundled
  changes). It has one logical KV pool (10.74 M tokens here, from the startup log), and each stage holds only its
  own layers' weights.
- PP buys **throughput, not latency**. SGLang does not pipeline one request's chunks across stages
  (`#inflight-req: 1`). An isolated 66k cold request took 37.5 s on PP4 vs 14.2 s on TP4/DPA (teammate, second-hand).
  One PP4 instance saturated at about 3.0 req/s in the teammate's 4+8 shape.
- After the switch the levers are PP-specific: chunk size (8192 was best), `--pp-async-batch-depth 1` (+2.5 %), and
  `SGLANG_PP_COMM_OVERLAP=1` (child handoff, +1.7 %; needs a correctness patch). The remaining limit is the lockstep
  ring and the per-step CPU work (stages only 52-76 % GPU-busy). Layer rebalancing did not help.
- Plan for the correctness hazard: any PP knob that lets the scheduler CPU run ahead of the GPU (async depth, comm
  overlap) exposed a chunk-KV race that corrupted output under real acceptance (child `pp-comm-overlap`,
  case `best-stack-garble`).

## Tree position

- Parent handoff: `prefill` (Prefill leg). Ancestors: `prefill` -> `root`.
- Child handoffs: `pp-comm-overlap` (SGLANG_PP_COMM_OVERLAP=1, PP tensor comm on a dedicated stream).
- Sub-items covered inline (no handoff of their own), see "Sub-items":
  - `pp-integration-pitfalls`: PP integration pitfalls (embed hidden size, affinity, denominators, overlap schedule).
  - `pp-async-batch-depth`: `--pp-async-batch-depth` (edge `hazard -> best-stack-garble`).
  - `pp-lockstep-bubbles`: PP lockstep ring and inter-step CPU bubbles (edge `related -> hicache-evict-headroom`).
- Cross-links (edges from tree.final.json):
  - `requires -> router-dp-rank-affinity` (with one PP prefill DP rank, the router's prefill-rank -> decode-rank affinity must be OFF).
  - `requires -> prefill-mtp-seed` (the PP prefill must carry the decode's EAGLE flags so the transfer carries draft KV).
  - `supersedes -> offloaderv2` (weight offload was dropped on the PP prefill).
- Incoming links: `shape-4plus4-pp4-dpa4` `composed-of -> prefill-pp4-tp1`; `offloaderv2` `superseded-by ->
  prefill-pp4-tp1`; `cross-rank-fix` `enables -> prefill-pp4-tp1`;
  `case-dcp-decode-leg` `exercised -> prefill-pp4-tp1`; `hicache-evict-headroom` `related -> pp-lockstep-bubbles`.
  (The garble case is reached through the child: `pp-comm-overlap` `causes -> best-stack-garble`.)

## How to run

Decision guide (in the order applied on GLM-5.2; one variable per run after step 2):

| step | what | when it applies | measured effect on GLM-5.2 | where |
|---|---|---|---|---|
| 1 | Diagnose: prefill queue p90, per-rank prefill load, decode slack | always first | TP4/DPA prefill queue p90 13.74-15.85 s at C56 (decode not saturated) | this README |
| 2 | Switch to TP1 x PPn (with the integration fixes below) | prefill queue-bound, DP-attention rank imbalance | ppdc1 27,426 vs dcpx11 25,197 at C56 (+8.8 %, bundled with 6 other changes); teammate 4+8 C88 +5.9 % vs TP4/DPA | this README |
| 3 | Chunk size | after PP | 8192 best: teammate 16384 -> 8192 +3.1 % (C88); ours 8192 -> 16384 -2.2 % (llr38), 8192 -> 4096 -1.9 % (llr17b, rejected) | this README |
| 4 | `--pp-async-batch-depth 1` | PP prefill with inter-step gaps | +2.5 % (llr11, C80); +7.2 % when prefill-bound (teammate); depth 2 -1.5 % | inline `pp-async-batch-depth` |
| 5 | `SGLANG_PP_COMM_OVERLAP=1` + chunk-wait patch v3 | after step 4 | +1.7 % mean of 3 (C80); removing it later cost -14.4 % at C104 | child `pp-comm-overlap` |
| 6 | Attack the lockstep ring (eviction headroom E1, no early send E4) | stages < 80 % GPU busy with ~100-250 ms gaps | E1 +2.6-3.0 % (teammate, in `hicache-evict-headroom`); E4 open | inline `pp-lockstep-bubbles` |
| - | Layer re-split | only if a profile shows layer compute imbalance | 19/19/20/20 -1.0 % (teammate) | inline `pp-lockstep-bubbles` |

Knobs of the switch itself (prefill only; see `items/command`):

| knob | value used | note |
|---|---|---|
| `--tp-size 1 --pp-size 4` | one 4-GPU instance | stage k = GPU k |
| `SGLANG_PP_LAYER_PARTITION` | `20,20,20,18` | last stage also holds the LM head and the MTP (NextN) draft layer, so it takes 2 fewer layers (from a GB300 Dynamo+SGLang recipe) |
| `--chunked-prefill-size` / `--max-prefill-tokens` | `8192` / `8192` | the teammate kit default was 16384; 8192 measured better |
| `--disable-overlap-schedule` | set | redundant: SGLang forces the overlap scheduler off for pp > 1 |
| `--mem-fraction-static` | `0.88` | 52-67 GB per GPU still free after KV allocation |
| `--max-running-requests` | `256` | |
| `--schedule-policy shortest-prefill-first` | set (in the same bundle) | separate lever (`prefill-spf`) |
| HiCache | `--enable-hierarchical-cache --hicache-size 250` (or 260) `--hicache-write-policy write_back --hicache-mem-layout page_first` | separate lever (`hicache`); write_back vs write_through 27,426 vs 27,457 at C56 |
| EAGLE flags on the prefill | same as the decode | required (`prefill-mtp-seed`) |
| OffloaderV2 args | removed | `--offload-group-size/-num-in-group/-prefetch-step/-mode` |
| model patch | read `config.hidden_size` instead of `embed_tokens.embedding_dim` | `items/code/pp-hidden-size.patch` |
| router | DP-rank affinity OFF (`PD_DP_RANK_AFFINITY=0` / router env `INFERA_PD_DP_RANK_AFFINITY=false`) | one prefill DP rank |
| scoring | per-GPU denominator must count tp*pp | `items/code/per-gpu-denominator.md` |

Procedure (a suggested order, not a checklist; the switch costs a model port plus several GPU runs, so start
with the cheap analysis in "Open directions"):
0. Analysis before any GPU run: read the existing run's prefill queue time, per-rank load and decode slack, read the
   PP code paths named in "Open directions", and search upstream for known PP + disaggregation issues. Go ahead only
   if the data points at prefill queueing with uneven rank load and the decode has slack.
1. Measure the TP/DPA prefill reference at the operating concurrency: prefill queue p50/p90, per-rank prefill load
   and queue, TTFT p50/p90, decode KV usage and prealloc waits, and the ISL of the mix.
2. Port the model to PP. Starting the PP instance once without HiCache makes teardown faster while debugging; look
   for AttributeErrors on non-first stages, and read the per-stage `KV Cache is allocated ... KV size` and
   `available_gpu_mem` lines (the most-loaded stage sets the pool size).
3. Harness: router affinity off, and the per-GPU denominator counts tp*pp (the GLM-5.2 check printed
   `PREFILL_TP=4`); take the deployment shape from the launch command rather than the result JSON. These protect
   the score's correctness; other bookkeeping can stay light.
4. Correctness with real acceptance (simulated acceptance says nothing about output): a cold long prompt, a
   GSM8K-style probe, and prompts longer than the chunk size. On GLM-5.2 PP4 passed GSM8K 0.9674 / 0.9682
   (teammate) before any async or overlap knob was added.
5. Perf run at the same concurrency, then a concurrency sweep; a PP prefill moves the saturation point.
6. Keep it if the gain clears the noise band (about +-1 % here) or the prefill queue / TTFT tail collapses with a
   neutral score, and check the gain is not just a lighter mix (closed-loop ISL falls as concurrency rises). If
   several PP knobs in a row land inside the noise band, step back to the structural options in "Open directions".

## Result

Score = AgentX total tok/s per GPU over all 8 GPUs (4 prefill + 4 decode) unless noted; 3600 s scored window;
simulated acceptance 3.61 (EAGLE 5/1/6). **Simulated acceptance means these scores say nothing about correctness.**
Run ids: dcpx11 = TP4/DPA prefill + DCP4 decode (the DCP decode reference); dpax1 = TP4/DPA prefill + DPA4 decode;
g3x1 = the earlier best stack (TP4/DPA prefill + OffloaderV2, SGLang v0.5.21); ppdc1-4 = PP4 prefill + DCP4 decode;
llr* = the later 4+4 series on a teammate's kit (PP4 prefill + DPA4 decode).

### The switch (own runs, 2026-10-23, `<prefill-node>` -> `<decode-node>` cross-node, DCP4 decode)

| run | prefill | conc | score | delta | prefill queue p50/p90 s | TTFT p50/p90 s | TPOT ms | ISL mean | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|
| g3x1 | TP4/DPA + OffloaderV2 (v0.5.21 stack) | 56 | 25,524 | ref (older stack) | 0.00 / 18.66 | 4.28 / 21.96 | 15.9 | 130.2k | reference | experiment |
| dpax1 | TP4/DPA (DPA4 decode) | 56 | 26,321 | ref | 0.00 / 15.85 | 3.32 / 18.18 | 16.7 | 130.6k | reference | experiment |
| dcpx11 | TP4/DPA (DCP4 decode) | 56 | 25,197 | ref | 0.00 / 13.74 | 3.46 / 15.32 | 18.4 | 129.8k | reference | experiment |
| **ppdc1** | **PP4 x TP1** + SPF + HiCache write_back + no OffloaderV2 + prefill mem 0.88 / max-running 256 + decode empty_cache patch with decode mem 0.88 + decode max-running 96 (= graph max 96); 6 changes besides PP4 | 56 | **27,426** | **+8.8 % vs dcpx11** (+4.2 % vs dpax1, different decode) | 0.00 / 0.14 | 1.68 / 3.59 | 19.3 | 130.3k | kept | experiment |
| ppdc3 | ppdc1 with write_through | 56 | 27,457 | +0.1 % vs ppdc1 | 0.00 / 0.06 | 1.60 / 3.17 | 19.4 | 130.2k | neutral | experiment |
| ppdc2 | ppdc1 config | 64 | 29,817 | | 0.01 / 0.26 | 2.17 / 5.40 | 21.2 | 124.8k | info (sweep) | experiment |
| ppdc2 | ppdc1 config | 72 | **31,128** | +23.5 % vs dcpx11 (different C) | 0.01 / 0.64 | 3.85 / 15.14 | 22.5 | 119.1k | best of sweep | experiment |
| ppdc4 | ppdc1 config | 80 | 31,076 | | 0.03 / 1.13 | 8.48 / 21.28 | 23.5 | 111.7k | info (plateau) | experiment |

Notes. ppdc1 changed seven things at once (PP4 plus 6 others: SPF + HiCache write_back + no OffloaderV2 + prefill mem 0.88 / max-running 256 + decode empty_cache patch with decode mem 0.88 + decode max-running 96 (= graph max 96); the user asked to take over a teammate's prefill options). Only write_back
was separated (ppdc3); the contribution of PP4 alone is **not measured**. The mechanism visible in the data is the
prefill queue collapse: p90 13.74 s -> 0.14 s. Single run per point. At C72-C80 the score plateaus. Across the sweep
C56 -> C80 the mean ISL falls 4-6 % per step (130.3k -> 111.7k), the prefill GPU prefix hit falls 0.877 -> 0.711
and TPOT rises 19.3 -> 23.5 ms. Which of these is the binding limit was not measured. In the transfer stats the 4 PP
stages were balanced, 2.96-3.33 GB/s each (~3.1 GB/s).

### Teammate measurements (second-hand, other node pair, 4 prefill + 8 decode GPUs, per GPU over 12 GPUs)

| comparison | reference | value | delta | conc | note |
|---|---|---|---|---|---|
| PP4 chunk 8k vs TP4/DPA prefill (cold) | 27,453 | 29,071 | +5.9 % | 88 | two variables (PP4 + prefill MTP, plus chunk 8k vs the TP4/DPA chunk); see the +17.3 % row. PP4 chunk 16k 28,202 (+3.1 % for 8k vs 16k); prefill queue mean 8.74, queued 81 % of the time |
| PP4 + prefill MTP vs TP4/DPA (cold) | 23,241 | 27,253 | +17.3 % | 64 | two variables (PP4 and prefill MTP); interactivity p90 51.4 -> 66.0 |
| same | 14,153 | 16,085 | +13.7 % (computed) | 32 | interactivity p90 73.2 -> 106.7 |
| PP4 chunk 8k C112 vs C88 | 29,071 | 29,540 | +1.6 % | 112 | **one PP4 prefill tops out ~3.0 req/s**: queue mean 24.3, queued 94 % of the time, new tokens 12.5k -> 13.1k/s |
| isolated 66k cold request, TTFT | TP4/DPA 14.2 s | PP4 37.5 s | 2.6x slower | 1 | `#inflight-req: 1`, one request's chunks walk the 4 stages serially |
| correctness PP4 + prefill MTP, real acceptance (HiCache off) | TP4/DPA 0.9697 | 0.9674 / 0.9682 strict / flexible | within +-0.005 | 64 | GSM8K 1319; real acceptance median 4.55 |
| same, HiCache on | TP4/DPA 0.9704 / 0.9697 | 0.9719 / 0.9712 | within +-0.005 | 64 | real acceptance median 4.54; GSM8K prefixes hit GPU cache, so the host read-back path was not exercised |

TTFT by new-token bucket at C88 (teammate): PP4 chunk 16k made the small requests (< 8k new tokens, 92 % of
requests) slower than TP4/DPA (p50 4.56 -> 6.73 s for < 2k). Chunk 8k brought them back (4.20 s). Requests with
>= 32k new tokens got faster at p50 (34.4 -> 26.4 s), but their p90 grew to 224 s, because shortest-prefill-first
keeps pushing long cold requests back.

### PP knobs after the switch (own, 4+4 kit, PP4 prefill + DPA4 decode, C80 unless noted)

| run | change | reference | score | delta | status | evidence |
|---|---|---|---|---|---|---|
| llr1 | teammate 4+4 kit reproduced (PP4 + DPA4) | teammate 37,310 | 37,392 | +0.2 % | base | experiment |
| llr11 | `--pp-async-batch-depth 1` | llr10 41,453 | 42,506 | +2.5 % | kept | experiment |
| llr15 | depth 2 instead of 1 | llr14 43,043 | 42,411 | -1.5 % | rejected | experiment |
| llr17b | chunk 8192 -> 4096 (decode mem 0.92 vs 0.93; single run) | llr14 43,043 | 42,225 | -1.9 % (-1.1 % vs llr14 config mean 42,689) | rejected | experiment |
| llr21 cfg | `SGLANG_PP_COMM_OVERLAP=1` (3 runs) | llr14 cfg mean 42,689 | 43,399 | +1.7 % | kept (child) | experiment |
| llr38 | chunk 8192 -> 16384 (llr35 stack, C96) | C96 mean 47,897 | 46,862 | -2.2 % | rejected | experiment |
| teammate | layer split 19/19/20/20 (4+8 C112) | 30,071 | 29,758 | -1.0 % | rejected | second-hand |
| teammate | `--pp-async-batch-depth 1` (4+8 C112, prefill-bound) | 30,071 | 32,235 | +7.2 % | kept (needs v3 patch) | second-hand |

Best stack built on this branch: llr37 = 48,204 mean of 3 at C104 (48,713 / 48,103 / 47,795). Not output-correct
under real acceptance without the v3 patch; see `pp-comm-overlap` and `best-stack-garble`.

Noise: run-to-run spread +-0.9 % at C80 (3 runs each of two configs) and about +-1 % at C104 (our 3 runs 47,795 / 48,103 / 48,713); a teammate's v3 stack showed about +-0.6 % at C104 (second-hand). Most rows above are single runs.

## Environment

- Hardware: 2 nodes x 8 AMD Instinct MI355X (288 GB HBM per GPU), 4 GPUs per leg. The prefill runs on
  `<prefill-node>` and the decode on `<decode-node>`, cross-node, with KV over Mooncake RDMA. ppdc rounds: GPU0-3,
  4 RDMA NICs, DCP4 decode. llr series: GPU4-7, 8 RDMA NICs, DPA4 decode.
- Software: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches). ppdc rounds: sglang overlay commit
  93034eba91 plus the PP hidden-size fix (ab7a898b77). llr series: sglang 0.5.22.dev20261018+g8dee3f6bdb (code reads
  at sglang e9b22a0818). Mooncake transfer engine, aiter kernels.
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`), MoE with 256 routed experts, DSA sparse attention, MLA latent KV, EAGLE MTP;
  KV cache fp8_e4m3.
- Workload: AgentX closed-loop agentic mix, 3600 s, warm-up per lane, mean ISL ~110-130k tokens.
- Details: `items/env/environment.md`.

## Watch out

- **Bundled attribution.** The +8.8 % of ppdc1 includes SPF, HiCache write_back, no OffloaderV2, prefill mem 0.88 / max-running 256,
  the decode empty_cache patch with decode mem 0.88 and decode max-running 96 (= graph max 96). PP4 alone was never isolated on our nodes. The teammate's +5.9 % (C88) is also bundled: the PP4 run carried
  prefill MTP and the TP4/DPA reference was cold without it, so PP4 alone was never isolated anywhere.
- **Latency regression for single long requests.** One request's chunks are serial across stages: 66k cold request
  37.5 s vs 14.2 s. Under light load, or when TTFT of long first turns matters, PP4 can lose.
- **Prefill capacity ceiling.** One PP4 instance saturated at ~3.0 req/s, ~13k new tok/s under load, vs 25.8k
  tok/s on cold prompts. The teammate's explanation (not separately measured): each small increment attends over a
  cached context of 100k+ tokens, and that work is not counted as new tokens. Size prefill capacity under long
  cached context, not on cold prompts.
- **Garble hazard.** `--pp-async-batch-depth 1` and `SGLANG_PP_COMM_OVERLAP=1` both exposed the PP chunk-KV race:
  a non-final chunk's KV is RDMA-read before its stage forward finishes. Fix = the teammate's v3 chunk-wait patch
  (child `pp-comm-overlap`). Gate with real acceptance and prompts longer than the chunk size.
- **Silent harness errors.** Per-GPU score divided by 5 instead of 8 until TP was reported as tp*pp. The result JSON
  still reported prefill TP4/PP1. Router affinity would have pinned all requests to decode rank 0.
- **Profiler artifacts on PP ranks.** Raw kernel sums in the ROCm traces were impossible (e.g. PP3 logits 95.8 % of 30
  steps). Use per-step medians and clip kernel ends to the next op.
- **Mix drift.** In the closed loop, mean ISL falls with concurrency (130.3k at C56 -> 111.7k at C80), so part of a
  higher score at higher C is a lighter mix.
- Open: whether TP2 x PP2 would be better (analysis says no for MLA, not measured); decoupling the ring (E4, no early
  send of the cached prefix); a bucketed BF16 GEMM retune for TP1 prefill shapes (3,523 untuned shapes logged).

## Open directions

GLM-5.2 numbers here are priors (one model, one workload, mostly single runs), not rules.
- Not isolated or not tried: PP4 alone (ppdc1 bundled 6 other changes; the teammate's +5.9 % carried prefill MTP);
  PP vs a plain-TP (non-DPA) prefill; TP2 x PP2 (rejected by analysis only); E4 = early send of the cached prefix
  off (queued, no result); the per-iteration gloo `_pp_sync` and per-leaf write_back event syncs (code read, not
  modified); `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` (not run); BF16 GEMM retune for TP1 shapes.
- Could flip (inference): when the prefill is not queue-bound or DP-attention ranks are balanced (the measured
  effect is the queue collapse); under light load or TTFT-sensitive long cold first turns (66k: 37.5 s vs 14.2 s);
  when stage time is layer compute rather than host gaps (layer split might then matter); on a non-MLA model where
  TP does not replicate latent KV (weakens the TP2 x PP2 argument); with short ISL / little cached context (the
  ~13k vs 25.8k new tok/s gap was attributed to 100k+ cached context).
- If this lever stalls: step back to the shape. One PP4 instance topped out ~3.0 req/s and 2P1D won above ~C88
  for the teammate (`shape-pd-ratio-instances`); at C96+ the decode bound (`shape-4plus4-pp4-dpa4`, `decode-dpa-vs-dcp`);
  ring host fixes (`hicache-evict-headroom`); PD vs aggregated (`deployment-shape`).
- Cheap analysis before a GPU run on a new model:
  - Code (LSP/serena): `event_loop_pp_disagg_prefill` (scheduler.py), the pp > 1 override in
    `arg_groups/overrides.py`, `check_hicache_events` -> `_pp_sync`, `maybe_send_cached_prefix_chunk` ->
    `kv_to_page_indices`, the allocation-policy check in `pd_disaggregation_hook.py`, and the model file for
    first/last-stage-only attributes (`embed_tokens.embedding_dim` in `deepseek_v2.py`).
  - Upstream: search sglang issues/PRs on PP + disaggregation, PPMissingLayer, `--pp-async-batch-depth` and
    `SGLANG_PP_COMM_OVERLAP`; GLM-5.2 example: sglang #34465 (same hidden-size fix, closed unmerged).
  - Metrics/traces: prefill queue p50/p90 and per-rank load, decode KV usage / prealloc waits; on a PP prefill,
    per-stage GPU busy and inter-step gaps from a cross-rank aligned trace (clip kernel ends).
  - Decision (inference): sub-second prefill queue or a binding decode makes the switch unnecessary; queue p90 in
    seconds with uneven ranks and decode slack makes it worth running; ms-scale p2p time inside 100+ ms gaps
    points to host-side fixes, not layer re-splits.

## Sub-items

### pp-integration-pitfalls — PP integration pitfalls [agnostic SGLang PP]

| pitfall | symptom | fix | evidence |
|---|---|---|---|
| Non-first stages read `self.embed_tokens.embedding_dim` | AttributeError at model construction (`embed_tokens` is a `PPMissingLayer` on stages that do not own the embedding), in the gfx95 aiter MoE buffer-sizing block (`_use_aiter_gfx95 and n_routed_experts == 256`) | read `config.hidden_size` at both sites (`items/code/pp-hidden-size.patch`; the teammate kit mounts a patched `deepseek_v2.py` into the prefill only; on another image build the hunks applied at a +3 line offset) | experiment + code read |
| One prefill DP rank vs prefill-rank -> decode-rank affinity | affinity would pin every request to decode DP rank 0; with a DP1 DCP decode, ranks 1-3 would get 503 | `PD_DP_RANK_AFFINITY=0` whenever the prefill is PP or the decode is DCP; verify from the router's startup config line | code read |
| Per-GPU denominator | harness derived GPU count from TP: prefill TP1 x PP4 counted 1 GPU, per_gpu = total/5 | report TP = tp*pp; check `PREFILL_TP=4` in runtime.env before comparing | experiment |
| Result metadata mislabels the shape | JSON said tp 8, prefill_tp 4, prefill_pp 1, prefill_dp_attention true for a PP4 prefill | take the shape from the launch command / engine config kept next to each result | experiment |
| Overlap scheduler | `--disable-overlap-schedule` is redundant: overrides force it off for pp > 1; PREFILL with pp > 1 always runs `event_loop_pp_disagg_prefill` | use PP-specific levers (async depth, comm overlap) | code read |
| `prefill_complete` decode allocation policy | rejected for pp > 1 (and with decode radix) | stay on `early` | code read |
| OffloaderV2 on PP | each stage holds only its layers (93.5-104.8 GB of weights per stage, plus 21.6 GB draft on the last) | strip the offload args (`supersedes -> offloaderv2`); a run with offload from another workstream was -19 % (not paired) | inference |
| HiCache teardown | pinned host pools make VRAM release take 10-65 min after a failed start | debug PP start-up with HiCache off | experiment (teammate) |

Lesson: when a new parallel layout is enabled, audit every model-construction access to first/last-stage-only
modules, every router rule that maps rank i to rank i, and the scoring denominator before trusting any number.

### pp-async-batch-depth — `--pp-async-batch-depth` [agnostic SGLang PP]

The overlap scheduler is forced off for pp > 1, so the async batch depth is the PP-specific overlap knob. Depth d
gives a microbatch ring of pp_size + d slots (5 at depth 1). The depth > 0 path moves the output exchange before the
launch (code read).

| run | depth | reference | score | delta | other | status |
|---|---|---|---|---|---|---|
| llr11 (C80) | 1 | llr10 41,453 | 42,506 | +2.5 % | PP0 1.74 (llr7) -> 1.99 batch/s; TTFT p50/p90 4.24/11.29 -> 3.65/9.52 s; KV xfer p50 1.96 -> 1.54 s; decode_bootstrap p90 2.18 -> 1.19 s | kept |
| llr15 (C80) | 2 | llr14 43,043 | 42,411 | -1.5 % | prefill_forward p50 1.62 -> 1.97 s; TTFT p90 10.64 s | rejected |
| teammate 4+8 C112 (prefill-bound) | 1 | 30,071 | 32,235 | +7.2 % | beat 481 -> 414 ms, prefill new tokens +8.5 % | kept, second-hand |
| teammate 2P1D C176 (decode-bound) | 1 | 38,392 | 37,761 | -1.6 % | decode-bound point | neutral, second-hand |

Hazard (`hazard -> best-stack-garble`): the teammate's first correctness check skipped long contexts. Later, depth 1
reproduced the PP chunk-KV race per request at concurrency 1. It is correct only with the v3 chunk-wait patch (child
`pp-comm-overlap`). Lesson: test prefill overlap knobs at a prefill-bound point, and validate them with long chunked
prompts under real acceptance.

### pp-lockstep-bubbles — PP lockstep ring and inter-step CPU bubbles [agnostic SGLang PP]

Measured (experiment; the first bullet is our own trace, all trace bullets after it are a teammate's traces of the
best stack, second-hand, simulated acceptance 2.99, one capture each):
- llr7r trace (own) (C80, before async depth): real GPU work 72.5 / 73.6 / 76.3 / 75.3 % of the clean cycle on PP0-3. Mean
  inter-step gaps 101.0 / 98.7 / 88.0 / 87.7 ms. PP p2p transfer ~3.8 ms per batch per link. In 33/33 clean pairs the
  long send kernel ends 1.3-1.6 ms after the receiver's CPU enters `_pp_recv_proxy_tensors`, i.e. the kernel is waiting,
  not transferring. PP0 step p50/p90 257.9/267.1 ms. Stage spread ~7 % (PP0 has 7 indexer-cache layers vs 5).
  Removing the gaps entirely would give at most ~+35 % (inference, arithmetic).
- Best-stack trace (teammate, llr37 + v3, C104): 27 steps aligned across the 4 ranks. GPU busy 236-247 ms/step vs idle
  before each step 188-222 ms/step. PP0 idle split: pp recv 61, sync 40, evict/load-back 28, hicache pp sync 28,
  pp send 23 ms. PP0 main stream 54 % busy, median gap 155 ms (PP1 186 ms, PP2 212 ms).
- Same stack + E1 (teammate, C104): GPU busy 248-263 ms/step, pre-step idle 220-246 ms/step; the sum of the stages'
  self-caused launch delays (~241 ms/step) roughly equals each stage's idle. Two delay classes: run_batch blocking
  ~120 ms/step (the early-send `.cpu()` below, 89-140 ms each, 49-70 times in 120 steps) and sends blocked by the
  downstream stage ~110 ms/step.
- The stages run in lockstep: stage-to-stage offsets equal the beat (median ~368-371 ms; with E1 295-336 ms). Stalls
  travel backward around the ring: one stage idles ~770 ms per step in steps 2-5, rotating PP3 -> PP2 -> PP1 -> PP0.
  Per-stage attribution therefore under-blames the stage where a delay starts.
- One identified source: the early send of the cached prefix does a device->host copy (`kv_to_page_indices`,
  `.cpu()` on the schedule stream; the teammate's reading is that it waits for the previous forward). On PP1 it
  blocked the scheduler 459.8 ms over 16 calls in 30 steps (PP2 50.1 ms x10, PP3 16.2 ms x9, not listed on PP0). Candidate fix
  `SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=0` (E4) was queued; there is no result yet (open).
- HiCache bookkeeping adds a blocking gloo `_pp_sync` per iteration, and write_back event syncs including one per
  evicted leaf (code read, own; not modified or tested). In the llr7r trace the event-loop synchronize took 2,980 ms
  over 15 calls and writing_check 536.6 + 196.1 ms on PP0. Eviction headroom E1 is in `hicache-evict-headroom`: beat 381 -> 328 ms, +2.6-3.0 %,
  teammate.
- Layer re-split 19/19/20/20: -1.0 %. Stage time differences were unchanged and the prefill KV pool shrank 10.74 M
  -> 10.10 M tokens (teammate, second-hand). The teammate's reading, consistent with the traces above but not
  isolated: stage time is set by scheduling overhead, not layer compute.
- TP2 x PP2: judged not worthwhile for this MLA model (2 all-reduces per layer, duplicated indexer work, latent KV
  replicated across TP ranks halves cache tokens). This is inference, not measured.
- Profiler trap: raw module totals on PP ranks were physically impossible (PP1 dsa_indexer 89.9 %, PP3 logits
  95.8 % of 30 steps). ROCm records late kernel end timestamps; clip each end to the next op on the same stream.

Lesson: in a PP prefill, measure per-stage GPU busy and the CPU stack inside each inter-step gap. Build a
cross-rank aligned critical-path view, because in a ring the stage that waits is not the stage that caused the
wait. When the transfers take milliseconds but the gaps take ~100-250 ms, the fix is host-side (slack slots, async
sends, fewer blocking syncs and implicit D2H copies), not layer rebalancing.

## Sources

- pack-up ppdc-pp4-dcp4 (2026-10-23): README results table, opt.readme (changes 1-8), notes 1-5, results summary.tsv,
  per-stage census / prefill memory lines, transfer stats, deepseek_v2 PP patch, harness config (DCPX_PP block), gpuchk.
- pack-up llrepro-pp4-dpa4 (2026-10-24): README (llr1 reproduction), kit worker.sh (PP4 prefill args), deepseek_v2 patch.
- pack-up llrepro-atomdyn-tune (2026-10-25): README results llr10-llr17, trace report section 3 (prefill), code read C.
- optimization ledger (2026-10-28): rows A-1, A-11, A-15, A-17, A-21, A-37, A-38; open item prefill BF16 GEMM retune.
- teammate notes 2p1d-v0522 (2026-10-21/22): PP4 correctness, 66k cold request, chunk 16k vs 8k at C88, C112 ceiling,
  C64/C32 points.
- teammate notes prefill-car (2026-10-23/24): step 3 (layer split, async depth), 2P1D C176.
- teammate notes prefill-opt (2026-10-27/28): pp-critical, timelines, sched-pp1, pp_stage_times, trace module totals,
  TP2xPP2 analysis, result metadata vs engine config.
- patch inventory (2026-10-27): S13 (PP hidden size), public reproduce section 4 (topology in result JSON).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/pp-hidden-size.patch` (unreleased historical overlay, diff or raw log).
