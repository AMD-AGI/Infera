# Reproduce the stronger reference, then gap-analyze stage by stage

## Purpose

This node is a **method**, not a knob. When someone else's kit (a teammate, a vendor recipe, a published CI number)
beats your stack on the same workload, do not argue about configs. Do three things in order:

1. **Align the measurement** (duration, warm-up, scheduler caps, client version, scoring denominator) so the two numbers
   are comparable at all.
2. **Reproduce the reference verbatim on your own nodes** (same kit, same image recipe, image IDs checked on both
   nodes). If you land within noise, the reference becomes your differential reference ("对拍" baseline): every later
   change is one variable against it, and hardware/cluster effects are separated from config effects.
3. **Gap-analyze stage by stage**: compare completed requests, TTFT split by request-lifecycle stage and by decode
   DP rank, per-rank request counts, step time (TPOT/ITL), transfer stage, and prefill queue/forward. Find the ONE stage
   that differs; everything that is equal is ruled out with data, not with reasoning.

- **Bottleneck it targets:** any; it is how you find which stage differs from a faster reference. It is a sub-method
  of bottleneck localization.
- **Transferability:** [agnostic]. Stage names below are SGLang PD names; any engine that exports per-stage request
  latency histograms per DP rank supports the same procedure.

**Takeaway for a new model.** On GLM-5.2 our own 4+4 stack (ppda1 = PP4 prefill + DPA4 decode, our image and harness)
scored 34,288 tok/s/chip against a teammate's 37,310 on the same shape at C80. Decode step time, prefill
queue/forward and KV transfer were equal on both sides. The whole gap sat in TTFT, inside the decode `decode_bootstrap`
stage (waiting for decode KV pre-allocation): 3.69 / 7.45 / 5.20 / 3.60 s per DP rank vs 1.19 / 0.96 / 1.65 / 1.22 s.
Our four decode ranks had received exactly 2,379 requests each (count-based pick); the reference's router balanced by
in-flight input demand (R2). Turning R2 on alone gave +6.6 % (36,543; single run; the router log confirmed the demand
mode engaged). Separately, the teammate's kit was run unchanged
on our nodes (llr1): 37,392 vs 37,310 (+0.2 %), and that reproduction became the base of every later step up to the
48.2k stack. In an earlier cross-cluster comparison (second-hand, a teammate's single run), aligning the measurement
window and warm-up together with scheduler caps and one kernel switch (no tuning lever under test) moved the
teammate's run from 16,891 to 20,517 tok/s/GPU (+21.47 %), so an unaligned comparison can be wrong by more than any
single lever.

## Tree position

- **Parent handoff:** `bottleneck-localization`, "Locate the binding PD stage (queue states, Little's law)".
- **Child handoffs:** none (leaf).
- **Sub-items covered inline** (see "Sub-items"):
  - A. Measurement alignment before comparing (teammate cross-cluster C80, B4 cross-cluster reproduction).
  - B. Verbatim reproduction of the reference kit (llr1).
  - C. Stage-by-stage gap decomposition (ppda1 vs the reference).
  - D. Evidence audit when merging two tuned stacks (ours vs llr7, argdiff).
  - E. Read-only multi-agent diff workflow (readers + adversarial verifiers + planner).
- **Cross-links (edges in tree.final.json):**
  - `found -> router-r2-decode-demand` (the lever this gap analysis found; its A/B detail lives there).
- **Related nodes (not edges):** `request-tracing` (the stage names and lifecycle), `matched-load-step-time` (compare
  step time at matched load, not raw TPOT), `research-adversarial-verify` and `idea-ranking-ledger` (the workflow
  pattern in sub-item E), `debug-loop` (differential reference in debugging).

## How to run

`items/command` holds the commands; `items/code/` holds the three analysis scripts.

**Knobs / inputs (no engine knob; these are the measurement settings worth matching between the two sides; the table is
guidance from GLM-5.2, align what can move the score and skip the rest):**

| item | value used on GLM-5.2 | why it matters |
|---|---|---|
| scoring window | `DURATION=3600` (AgentX profiling seconds) | closed-loop replay: a 1200 s window had a different effective concurrency (43.55 vs 61.63) |
| warm-up | `WARMUP_PER_LANE=10` (`AGENTX_WARMUP_REQUESTS_PER_LANE=10`) | same |
| concurrency | `CONC=80` | the target point |
| client / workload | same InferenceX commit (918524ff), same trace set and seed | ATOM CI used another client commit (288471b3); numbers from different clients were not mixed |
| scoring denominator | total tok/s per GPU over ALL GPUs of P and D (8 for 4+4) | a PP stage counts as GPUs (TP x PP) |
| simulated acceptance | `SGLANG_SIMULATE_ACC_LEN=3.61` on both sides | acceptance changes decode output rate |
| scheduler caps that are not under test | e.g. P/D max-running and graph cap, grouped-topk kernel switch | the teammate's alignment changed them to match before comparing |
| image | same Dockerfile + default build ARGs; compare image IDs on both nodes | a rebuilt image ID differs; record it |

**Procedure.** The steps are a guide and a minimum bar, not a checklist to polish; skip what your engine cannot export
and spend the saved effort on the stage that differs. Reproduction (step 3) costs GPU hours, so start with step 0.
0. **Analyse before running anything** (see "Open directions" for the code paths, upstream PRs and metrics): read the
   reference's result JSON, `server_args` lines, router startup log and per-stage, per-rank histograms if they exist.
   If the existing artifacts already name one differing stage, go straight to step 4/5 on them; reproduce only when
   the environment (image, cluster, transport) could explain the gap and an experiment can tell those apart.
1. **Collect both sides' raw artifacts:** client result JSON, server metrics export (per-stage histograms, per DP rank),
   router startup log, `server_args` lines of every engine, docker env lines, site/launch scripts.
2. **Align measurement knobs** (table above). If the reference cannot be re-run, at least read its window, warm-up,
   client commit and denominator from its result JSON and runtime env; an unaligned comparison can be off by more than
   any lever (Watch out), so treat it as a hint, not a gap.
3. **Reproduce the reference on your nodes.** Use its kit unchanged, rebuild its image from the same Dockerfile at the
   same commit (default ARGs), `docker save | ssh <decode-node> docker load`, check the image ID is identical on both
   nodes. Only site-specific values change (node IPs, GPUs, RDMA devices, work dir). Record every unavoidable diff
   (e.g. a patch applied at a line offset). Accept the reproduction if score, qps and mean ISL are within the noise
   band; also compare TTFT p50/p90 and TPOT.
4. **Decompose the gap** (whether or not step 3 was possible):
   - score ratio vs completed-request ratio (if they match, the gap is request throughput, not tokens per request);
   - mean ISL / output length (mix drift);
   - TTFT mean/p90 and time after first token (e2e - TTFT) — splits prefill-side vs decode-side;
   - per-stage request latency per role and DP rank (`items/code/stage_diff.py` on two `/metrics` snapshots or two
     server-metrics exports): prefill queue, forward, transfer_kv, decode_bootstrap, decode_transferred, waiting;
   - per-rank request counts (histogram `_count` per `dp_rank`): exactly equal counts mean a count-based pick;
   - for a pre-allocation wait: sample per-rank `num_decode_prealloc_queue_reqs`, `token_usage`, `num_running_reqs`
     every 5 s and attribute each queued sample (`items/code/prealloc_attrib.py`): own rank KV-full? another rank
     under 0.8 with an empty queue? running cap reached?
   - rule out pool size, running caps and graph coverage with the logs (KV pool tokens per rank, captured bs list).
5. **Diff the configurations** preferably after step 4 names the stage (a full diff first tends to produce many
   unranked candidates): `items/code/argdiff.py` on the two `server_args` lines,
   plus the docker env lines and router flags. Classify every difference as (a) touches the differing stage,
   (b) cannot touch it (show why with data or a code read), (c) unknown.
6. **Emit a ranked one-variable experiment list**: for each candidate, the exact change, the expected direction,
   the metric that confirms it, and risks (correctness, OOM). Run them one at a time against the stated reference.
7. **When merging two tuned stacks** (after reproducing theirs), audit your own items as
   (measured gain?, absent from the reference?, applicable to its shape?) before porting; bundles and rules without an
   isolated measurement are not gains.

**Decision rule.**
- Reproduction accepted when score and qps are within the noise band (about ±3.5 % per run, see "Noise band") with the
  mean ISL within about 1 % (our rule of thumb, not a measured threshold); otherwise find the environment difference
  before tuning.
- The gap is "located" only when one stage's difference (summed over ranks, weighted by requests) accounts for the
  TTFT/e2e difference and the other stages are equal within noise.
- A lever found this way is kept only after its own one-variable A/B (see `router-r2-decode-demand`).

## Result

Scores are AgentX total tok/s per GPU with simulated MTP acceptance 3.61 (no correctness claim). All single runs.

| label | what | reference | value | delta | conc | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| llr1 (= the teammate's 4+4 kit run unchanged on our nodes) | verbatim reproduction, rebuilt image, 8 RDMA rails | teammate 37,310 | 37,392 | +0.2 % | C80 | 4+4: PP4xTP1 prefill + TP4/DPA4 decode, cross-node | 2026-10-23 | kept (became the base of all llr runs) | experiment, one run each side |
| ppda1 (= our own 4+4 stack, our image/harness) | gap to the reference | teammate 37,310 | 34,288 | -8.1 % | C80 | 4+4 PP4 / DPA4 | 2026-10-23 | info | experiment |
| ppda3 = ppda1 + R2 (lever found by the gap analysis) | router env only | ppda1 34,288 | 36,543 | +6.6 % | C80 | 4+4 | 2026-10-23 | kept | experiment (detail in `router-r2-decode-demand`) |
| teammate cross-cluster C80, aligned vs our C80 (second-hand) | measurement knobs aligned (3600 s, warm-up 10/lane, P/D caps 256, grouped-topk 1) | our P8D8 C80 19,513.23 | 20,517.14 | +5.14 % | C80 | P8D8 TP8/DP8 DPA, prefill HiCache | 2026-09-22 | info | second-hand experiment |
| same, aligned vs the teammate's own unaligned run (second-hand) | alignment only (1200 s -> 3600 s window etc.) | 16,891.12 | 20,517.14 | +21.47 % | C80 | P8D8 | 2026-09-22 | info | second-hand experiment |
| teammate B4 recipe reproduced on our cluster (second-hand) | exact image chain rebuilt, datasets hash-identical | output 171.95 tok/s/GPU | 171.43 | -0.30 % (total -1.03 %) | C80 | P8D8 | 2026-10-09 | info | second-hand experiment |
| audit ours vs llr7 (llr7 = reproduced kit + KF kernels + decode custom AR + decode TOPK_V2=false, 41,679) | which of our measured gains to port | - | no item cleanly qualifies | - | C80 | 4+4 | 2026-10-24 | info | code-read + logs |

**Gap decomposition, ppda1 vs the reference (C80, both from the client result JSON and the engine stage histograms).**

| | ours (ppda1) | reference (teammate) |
|---|---|---|
| score tok/s/chip | 34,288 | 37,310 |
| completed requests | 8,605 | 9,264 |
| qps | 2.372 | 2.553 |
| TTFT mean / p90 s | 9.10 / 22.95 | 5.53 / 10.83 |
| time after first token (e2e - TTFT) s | 19.36 | 19.31 |
| TPOT / ITL ms | 20.0 | 20.3 |
| decode `decode_bootstrap` mean per DP rank s | 3.69 / 7.45 / 5.20 / 3.60 | 1.19 / 0.96 / 1.65 / 1.22 |
| decode `decode_transferred` mean per DP rank s | 6.93 / 7.40 / 6.94 / 7.44 | 7.21 / 6.77 / 7.92 / 7.16 |
| requests per decode DP rank (histogram count) | 2,379 x 4 | 2,708 / 2,923 / 2,152 / 2,418 |
| decode KV pool per rank | 3.04M tokens | 3.00M tokens |
| prealloc queue (sum over ranks) mean / max | 10.7 / 52 | 1.6 / 25 |
| prefill `prefill_bootstrap` mean per PP rank s | 5.00 / 5.02 / 5.03 / 5.05 | 1.25 / 1.23 / 1.21 / 1.19 |
| prefill queue / `prefill_forward` mean (PP rank 0) s | 3.21 / 2.26 | 3.16 / 2.25 |

- Score ratio = completed-request ratio (9,264 / 8,605); time after first token equal -> the gap is TTFT.
- About 3.8 s more `decode_bootstrap` on our side vs a 3.6 s TTFT gap.
- The prefill side showed the same size of difference in `prefill_bootstrap` (about 5.0 vs 1.2 s), while prefill queue,
  forward and transfer were equal. Reading it as the same wait seen from the prefill side (the prefill request waiting
  for the decode allocation) is an inference, not checked in code.
- The prealloc-queue numbers were sampled differently on the two sides (ours: `/metrics` every 5 s; reference: log
  lines in 10 s bins); the difference (10.7 vs 1.6) is far larger than that method difference.
- Decode stage means on both sides are from cumulative server histograms (warm-up included); the per-stage values were
  extracted for this handoff from the analysis' histogram comparison table (`items/result/gap_decomposition.md`).
- Attribution of the queued samples (5 s `/metrics` samples, decode ranks): the rank with a waiting queue was itself
  at >= 0.9 KV usage in 75.8 % of cases; in 93.4 % of cases another rank was below 0.8 usage with an empty queue; the
  queued rank was at the running cap in 0.3 %.
- Ruled out with data: decode KV pool size (+1.4 % for us), running cap / graph coverage, KV transfer (our per-request
  transfer rate 2.7-4.8 vs 1.9-3.2 GB/s; transfer stage equal), prefill (same queue, forward, transfer stage times).
- The mechanism "count-based pick ignores per-rank KV demand" was labelled INFERRED in the analysis; the lever was then
  confirmed by its own A/B (ppda3 +6.6 %, router log showed the demand mode engaged with 8,437 of 10,056 picks changed).

**Reproduction detail, llr1 vs the reference.**

| | reference (teammate, its own nodes) | llr1 (our nodes) |
|---|---|---|
| score | 37,310 | 37,392 |
| qps | 2.553 | 2.557 |
| mean ISL | 115.9k | 116.0k |
| TTFT p50 / p90 s | 3.75 / 10.83 | 3.54 / 10.14 |
| TPOT ms | ~20.3 (ITL) | 20.5 |
| KV transfer p50 / p90 s | - | 1.65 / 3.98 |

Known diffs: rebuilt image ID differs from the teammate's; one model-file patch applied at a +3-line offset; site values
(nodes, GPUs 4-7, 8 rails, work dir) changed; the AgentX client container kept instead of `--rm`.

**What came after (from the reproduced base, one variable at a time, context only):** llr3 = llr1 + index_share
37,743 (+0.9 %); llr4 = llr3 + detokenizer 4 37,601 (neutral); llr2 = llr1 + decode mem 0.95 35,997 with qps +2.4 %
and mean ISL -6 % (ambiguous, not a bad point). The chain reached 48,204 (mean of 3, llr37) by 2026-10-28.

**Noise band and replicates.** One run per point. Run-to-run noise was taken as about ±3.5 % (second-hand: a
teammate's repeat measurement on a different setup, a same-node mixed example at C48, not this 4+4 C80 PD shape; the
noise of this shape was not measured here); the closed-loop mix (mean ISL) moved by up to 6 % between runs of the same family (llr2). The
reproduction's +0.2 % is well inside that band; it shows "no detectable difference", not equality.

## Environment

See `items/env/environment.md`.
- Hardware: 8x MI355X nodes; 4+4 cross-node (`<prefill-node>` GPU4-7 -> `<decode-node>` GPU4-7 for the reproduction,
  GPU0-3 for our own stack), KV over Mooncake RDMA (8 rails in the kit, per-GPU rails in our stack).
- Reference image: `${IMAGE}` (SGLang v0.5.22-based ROCm image built from Infera fdbafb60 `deploy/docker/Dockerfile.sglang`,
  sglang 0.5.22.dev20261018+g8dee3f6bdb). Our stack: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches,
  sglang overlay 93034eba91).
- Workload: AgentX via InferenceX 918524ff, C80, 3600 s window, 10 warm-up requests per lane.

## Watch out

- **Unaligned comparisons lie by more than any lever.** The teammate's aligned 3600 s run scored 21.47 % above its own
  unaligned 1200 s run (window, warm-up, P/D caps and the grouped-topk kernel switch changed together; no tuning lever
  under test, but not a pure measurement change either; second-hand, single run); the effective concurrency differed (43.55 vs 61.63). Check window, warm-up, client commit,
  caps and denominator before reading any gap.
- **Score alone misleads in closed-loop replay.** llr2 served +2.4 % qps with TTFT p90 -36 % yet scored -3.7 % because
  its mean input was 6 % shorter. Report qps, TTFT/TPOT, stage histograms and the ISL change with every score.
- **Server-side histograms are cumulative and include warm-up**; the reference's snapshots counted more requests than
  the client. Use per-stage means and per-rank counts for comparison, client numbers for TTFT/score; do not compare
  server-side cache-hit or TTFT counters across sides.
- **Result metadata can be wrong**: the result JSON listed pp=1 / tp=4 for both PP4 runs. Trust launch commands and
  `server_args` lines.
- **Feature switches must be verified in the running binary.** The router env name differs per build; read the router
  startup Config line (and per-pick logs) instead of trusting the env you passed. Before that log was found, an audit
  had to write "+6.6 % is measured; that R2 caused it is not proven".
- **Reproduction is not identity**: rebuilt image IDs differ, patches may land at offsets, cluster transport settings
  must be adapted (e.g. `MOONCAKE_DISABLE_HIP_DMABUF`, rails per rank). Record each.
- **Equal is "within noise", from one run each.** Several percent cannot be attributed to the cluster from single runs.
- **Analysis drafts contain errors.** In the multi-agent workflows the adversarial critic found wrong citations, effect
  numbers carried over to 2x payloads, a misattributed feature (R2 credited to us; it was the teammate's), and omitted
  contrary data. Keep a critic pass and label every claim VERIFIED / INFERRED / unknown.
- **Simulated acceptance (3.61) is not correctness.** All scores here are throughput-only.
- Open: the decode `fake_output` stage was 58 ms vs 0.5 ms (cause unknown, ~1 % of TTFT); the effect of the image
  difference between our stack and the reference was never isolated.

## Open directions

- **Not tried / not isolated on GLM-5.2** (results here are priors, not rules): the image difference between our stack and the reference (ppda3 36,543 vs
  37,310, -2.1 %, images differ); the decode `fake_output` stage (58 vs 0.5 ms, cause unknown); the run-to-run noise
  of this 4+4 C80 shape (single runs; ±3.5 % is second-hand); the rest of the ranked list (E2-E6) has no result in this
  analysis; audit class (c) items (GTT host pool, HiCache 260 GB, extra_slots 48, decode graph bs 64 / max running 96,
  `HSA_USERPTR_FOR_PAGED_MEM=0`) were never isolated; the `prefill_bootstrap` 5.0 vs 1.2 s reading as the same wait
  is not checked in code; the count-based-pick mechanism stayed INFERRED (the lever was confirmed by A/B only).
- **When the verdict could flip (inference)**: the located stage belongs to 4+4 C80 with ~116k mean ISL and uneven
  per-request KV; with short or uniform contexts, or a shape where decode is not KV-full (R2 was 0 % at P8D8), the gap
  can sit in another stage. An open-loop client may show less alignment effect than the closed-loop +21.47 %. A
  cross-cluster reference may not reproduce without transport changes (B4 needed DMABUF / rail settings).
- **If this lever stalls** (reproduction lands outside noise, or no single stage explains the gap): treat it as an
  environment question first (`image-provenance`, `rail-pinning`, `kv-transfer`), then re-localize
  (`bottleneck-localization`, `matched-load-step-time`, `request-tracing`) and consider structural options instead of
  more knob diffs: P:D ratio / instance count (`shape-pd-ratio-instances`), decode layout (`decode-dpa-vs-dcp`),
  prefill parallelism (`prefill-pp4-tp1`), shape choice (`deployment-shape`, `shape-4plus4-pp4-dpa4`).
- **Cheap analysis before a GPU run**: from existing artifacts, compare score ratio vs completed-request ratio, TTFT
  vs e2e-TTFT, `sglang:per_stage_req_latency_seconds{stage,dp_rank}` means and `_count` per rank,
  `num_decode_prealloc_queue_reqs` / `token_usage` per rank (`items/code/stage_diff.py`, `prealloc_attrib.py`), and
  the router startup Config line and per-pick logs. Code to open (LSP/serena, search by these names): the code that
  emits those per-stage histograms and the prealloc gauge in the engine, and the router's decode DP-rank pick behind
  `--decode-input-demand` (env `INFERA_DECODE_INPUT_DEMAND`). Upstream: Infera PR #188 (R2) and PR #213 (request
  weight) are the GLM-5.2 examples; search the engine's and router's issues/PRs for the differing stage name.
  Unnecessary if one artifact already shows a misaligned window/warm-up/denominator (align, not experiment), or the
  stage histograms are equal within noise (the gap is elsewhere, e.g. image); decisive when exactly one stage differs
  and a one-variable change targets it (as R2 did for `decode_bootstrap`).

## Sub-items

### A. Align measurement knobs before comparing (second-hand, teammate)
- A teammate's cross-cluster P8D8 C80 run (1200 s window, HiCache on) scored 16,891.12 tok/s/GPU vs our 19,513.23.
- After aligning only measurement and cap settings — `AGENTX_DURATION=3600`, `AGENTX_WARMUP_REQUESTS_PER_LANE=10`,
  `PREFILL_MAX_RUNNING=256`, `DECODE_MAX_RUNNING=256`, `PREFILL_GRAPH_MAX_BS=256`, `DECODE_GRAPH_MAX_BS=256`,
  `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1` (and keeping `PD_DP_RANK_AFFINITY=0`) — it scored 20,517.14 (+5.14 % vs ours,
  +21.47 % vs its own unaligned run). qps 2.68147 vs 2.61329; TTFT p50 5.46 vs 5.69 s, p90 23.07 vs 22.12 s; ITL p50
  13.33 vs 14.88 ms.
- Effective total concurrency (AIPerf `Effective * Concurrency`): ours 63.99, unaligned 43.55, aligned 61.63.
- Remaining differences: image nightly (0916 vs 0917), cluster, `MOONCAKE_DISABLE_HIP_DMABUF` 1 vs 0, cross-rank vs
  same-rank routing. Single run; several settings changed at once; it does not prove any one lever.
- A second teammate reproduction (B4 recipe rebuilt on our cluster: image chain rebuilt, client env checked key by key,
  dataset files hash-identical, KV capacity < 0.01 % off) landed at output 171.43 vs 171.95 tok/s/GPU (-0.30 %), total
  22,521.42 vs 22,755.73 (-1.03 %); TTFT p90 +8.2 %, ITL p90 +6.4 %; the differences concentrated in decode
  (40 vs 3 KV-budget-blocked requests). Transport settings had to change per cluster (8 shared rails per rank,
  `MC_ENABLE_DEST_LOCAL_RAIL=1`, `MC_IB_TIMEOUT=18`, `MOONCAKE_DISABLE_HIP_DMABUF=0`). One run each; the source cluster's
  run-to-run variance was not measured.

### B. Verbatim reproduction (llr1)
- Order set by the user: (1) reproduce the teammate's 4+4 C80, (2) our end-to-end options one at a time, (3) kernels.
- Kit: `${KIT_DIR}` (a reference PD example kit, Infera commit 06796e13) + its PP4 diff + a model file built from the
  image plus a two-hunk diff; three edits of ours (client without `--rm`, two empty-by-default decode hooks).
- Image rebuilt from Infera fdbafb60 `deploy/docker/Dockerfile.sglang` with default ARGs; shipped with
  `docker save | ssh docker load`; image IDs compared on both nodes.
- Site: `PREFILL_WORKERS=1`, prefill and decode GPUs 4-7, `RDMA_DEVICES=ionic_0..ionic_7`, `MC_GID_INDEX=1`,
  `MOONCAKE_DISABLE_HIP_DMABUF=0`, `PP4_CHUNK=8192`, `SIM_ACCEPT_LEN=3.61`, `CONC=80 DURATION=3600 WARMUP_PER_LANE=10`.
- Result 37,392 vs 37,310; all later llr rounds are one-variable deltas on this base.

### C. Stage-by-stage gap decomposition (ppda1 vs the reference)
Covered in "Result". The tools: `stage_diff.py` (per-stage, per-role, per-DP-rank count and mean from two Prometheus
snapshots) and `prealloc_attrib.py` (attribution of prealloc-queued samples). Output was a ranked list: E1 router R2
(the stage-matching candidate), E2 `SGLANG_OPT_USE_TOPK_V2=true` (does not target TTFT; needs a correctness check), E3
router R1 + session affinity (a code read showed no effect with one prefill worker), E4 decode custom all-reduce off,
E5 decode max-running 256, E6 prefill `HSA_NO_SCRATCH_RECLAIM=1`. E1 was run first and closed most of the gap
(36,543 vs 37,310, -2.1 %, images differ).

### D. Evidence audit when merging two stacks (ours vs llr7)
- Every own item classified: (a) measured gain + absent from llr7 + applicable: none cleanly; prefill mem 0.90
  (+3.7 %, different nodes, old TP4 DPA prefill) and OffloaderV2 G3 (G3 > G4 measured, gain over no offload not
  attributable) only partially; (b) measured but not applicable: the DCP-only `dcp_pack` fix (+23.8 %), the hashed
  transfer shard (DCP relayout only), the v0.5.21-only transfer shard mode; (c) absent but never isolated: GTT host
  pool, HiCache 260 GB, `disaggregation_decode_extra_slots` 48, decode graph bs 64 / max running 96,
  `HSA_USERPTR_FOR_PAGED_MEM=0`; (d) already present (cross-node, index_share, KF kernels, custom AR, TOPK_V2=false, R2).
- Verifier agents re-checked each claim and corrected several: R2 had been attributed to us (it is the teammate's,
  Infera PR #188, and was ON in every llr run via the kit); the custom-AR state of ppda3 was wrong; Mooncake envs listed
  as ours were the teammate's kit defaults.
- Tool: `argdiff.py` (diff of two `server_args` lines).

### E. Read-only multi-agent diff workflow
- The ppda1-vs-reference gap and the ATOM / Dynamo recipe comparisons were produced by read-only workflows: one diff
  reader per source, adversarial critic/verifier passes, then a planner emitting one-variable experiments with expected
  direction, confirming metrics and risks. Claims are tagged VERIFIED / INFERRED / unknown with the measurement that
  would settle each unknown.
- What the critic caught: ATOM timings assumed to carry over to payloads twice as large, effect numbers attributed to
  the wrong batch size or concurrency, wrong file/line citations, our own contrary data point omitted, a vendor number
  attributed to the wrong source.
- Lesson: independent readers + an adversarial reviewer; output a ranked one-variable experiment list, never a
  conclusion without a measurement.

## Sources

- Pack-up ppda-pp4-dpa4-kf (2026-10-23), gap-vs-reference C80 analysis; ppda1 server-metrics export; the gap
  workflow's per-stage histogram comparison table (decode/prefill stage means per rank, both sides).
- Pack-up llrepro-pp4-dpa4 (2026-10-24): README results table, notes §1-3, results/llr summary, image build and prep scripts, llr1 site env.
- Pack-up llrepro-atomdyn-tune (2026-10-25): analysis audit_ours_vs_llr7, coderead_r2_ec_kf, scripts argdiff.
- ATOM-vs-SGLang and InferenceX SGLang+Dynamo analyses (2026-10-23), CRITIC sections.
- Teammate pack-up 1p1d C80 cross-cluster (2026-09-22): aligned-comparison analysis, phase-c aligned config.
- Teammate B4 alignment on our cluster (2026-10-08/09): README and RESULT.
- Debug ledger entries 2026-10-23 14:1xZ (gap) and 18:20Z (llr1).
