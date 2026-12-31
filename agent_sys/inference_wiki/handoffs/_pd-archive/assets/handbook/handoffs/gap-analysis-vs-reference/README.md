# Reproduce the stronger reference, then gap-analyze stage by stage

Completed diagnostic/reproduction procedure and selected observed outputs.

This node is a **method**, not a knob. When someone else's kit (a teammate, a vendor recipe, a published CI number) beats your stack on the same workload, do not argue about configs. Do three things in order:

1. **Align the measurement** (duration, warm-up, scheduler caps, client version, scoring denominator) so the two numbers are comparable at all. 2. **Reproduce the reference verbatim on your own nodes** (same kit, same image recipe, image IDs checked on both nodes). If you land within noise, the reference becomes your differential reference (differential-testing baseline): every later change is one variable against it, and hardware/cluster effects are separated from config effects. 3. **Gap-analyze stage by stage**: compare completed requests, TTFT split by request-lifecycle stage and by decode DP rank, per-rank request counts, step time (TPOT/ITL), transfer stage, and prefill queue/forward. Find the ONE stage that differs; everything that is equal is ruled out with data, not with reasoning.

- **Bottleneck it targets:** any; it is how you find which stage differs from a faster reference. It is a sub-method of bottleneck localization. - **Transferability:** [agnostic]. Stage names below are SGLang PD names; any engine that exports per-stage request latency histograms per DP rank supports the same procedure.

## Source and conditions

Original recorded handoff: `gap-analysis-vs-reference`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| ppda1 (our own 4+4 stack) vs the reference | 34288 | 37310 |
| teammate cross-cluster P8D8 C80, aligned vs our C80 | 20517.14 | 19513.23 |
| teammate aligned vs its own unaligned 1200 s run | 20517.14 | 16891.12 |
| teammate B4 recipe reproduced on our cluster (output tok/s/GPU) | 171.43 | 171.95 |
| audit of our items vs llr7 (reproduced kit + KF + custom AR + TOPK_V2=false, 41,679) |  |  |

## Procedure

`items/command` holds the commands; `items/code/` holds the three analysis scripts and the reference kit as a patch
on Infera release v0.3.1 (`items/code/README.md`).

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
   any lever (Watch out 1), so treat it as a hint, not a gap.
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

## Applicability

This is a measurement and diagnosis method with no lever claim. It was exercised on GLM-5.2-MXFP4 on MI355X in a cross-node 4+4 PD shape (PP4 x TP1 prefill to TP4/DPA4 decode, KV over Mooncake RDMA) at C80, with SGLang v0.5.22-based ROCm images, the Infera Rust router and the InferenceX AgentX client 918524ff (3600 s window, 10 warm-up requests per lane, simulated MTP acceptance 3.61); every comparison is one run per side. The procedure applies to any engine that exports per-stage request latency histograms per DP rank; the located stage belongs to this shape and its long mix with uneven per-request KV (mean ISL about 116k).

## Watch out

1. Align the measurement before reading any gap: window, warm-up per lane, client commit, scheduler caps and the score denominator. A teammate's aligned and unaligned runs differed by more than any single lever, with several settings changed together (second-hand, single run).
2. Do not judge by the score alone, because the closed-loop mix varies between runs. Report qps, TTFT p50/p90, TPOT, stage histograms and the mean ISL change with every score.
3. Server-side histograms are cumulative and include warm-up. Compare per-stage means and per-rank counts, take TTFT and score from the client, and do not compare server-side TTFT or cache-hit counters across the two sides.
4. Trust launch commands and `server_args` lines over result JSON metadata, which listed pp=1/tp=4 for PP4 runs. Verify each switch in the running binary through the router startup Config line and per-pick logs, because env names differ per router build.
5. A reproduction is not identity: rebuilt image IDs differ, patches can apply at an offset, and cluster transport settings (`MOONCAKE_DISABLE_HIP_DMABUF`, rails per rank, rail pinning) must be adapted. Record each difference.
6. Single runs carry about ±3.5 % noise (second-hand, measured on a different setup), so "within noise" means no detectable difference, not equality.
7. Draft analyses contain errors: wrong citations, effect sizes carried over to other payload or batch sizes, a feature credited to the wrong owner, and omitted contrary data. Keep an adversarial critic pass, label claims VERIFIED or INFERRED, and do not count bundles or rules without an isolated measurement as gains when porting a stack.
8. Simulated MTP acceptance (3.61) gives throughput only and says nothing about correctness.
