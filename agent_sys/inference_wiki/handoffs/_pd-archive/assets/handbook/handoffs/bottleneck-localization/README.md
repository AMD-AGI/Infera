# Locate the binding PD stage (queue states, Little's law)

## Purpose

**What this is.** The parent method of the bottleneck-localization branch: how to name the one stage of a
prefill/decode-disaggregated (PD) pipeline that limits closed-loop throughput, before spending GPU time on levers.
It applies to every PD deployment and every bottleneck (prefill compute, prefill KV/prefix capacity, KV transfer,
decode admission/KV capacity, decode step, front-end CPU). Transferability: **[agnostic]**. Counter names below are
SGLang PD names; any engine that exports per-stage queue gauges and per-stage latency histograms supports the same
procedure.

**The method in five lines.**
1. Map the engine's counters onto five pipeline states (prefill input, prefill outbound / KV send, decode admission
   (pre-allocation), decode transfer-in, decode running vs its cap). **The queue grows immediately upstream of the
   slowest stage** and stays near-empty downstream of it.
2. Turn the queue gauges into per-stage residence times with Little's law (residence = mean over samples of the
   gauge summed over DP ranks / request rate). Validate by closure: on GLM-5.2 decode `#running / lambda` matched the
   client's `e2e - TTFT` within 0.05-0.28 s in all 9 windows checked (the source note rounds this to "0.2 s").
3. A queue only names a **candidate**. Call it the bottleneck only when a resource on that side is at its limit
   (GPU busy ~0.93-1.0, KV full with a pre-allocation queue, a process at 100 % CPU, a queue that keeps growing with
   load). Two independent direct evidences, contradictions resolved first.
4. For decode, compare step cost **at matched load** (bin the median step by the busiest DP rank's running count),
   never raw TPOT: in a closed loop TPOT moves with load, and load moves with the upstream stages.
5. Confirm the reading by **moving the bottleneck** (one-leg capacity/speed probe, P:D rebalance, concurrency step)
   with the predicted shift written down beforehand; re-run the whole read after every structural win.

**Takeaway for a new model.** On GLM-5.2 the binding stage was read at seven successive points (P1-P7,
2026-10-11 .. 10-28) and differed between consecutive points (decode step ->
KV send -> prefill device KV -> transfer stage -> TP/DP-attention prefill queue -> decode compute + KV -> prefill queue
again; see child `bottleneck-history`), and two readings had to be withdrawn because they rested on TTFT shares or
on "the most loaded side" alone. Set up the cheap instruments on day one (a 5-s `/metrics` sampler, batch-line
parsers, a stage-histogram differ), read the five states and the residences at the operating concurrency, check the
resource evidence, and only then pick the lever of the binding leg. Use the decode pre-allocation-wait fraction as
the decode saturation gauge when sweeping concurrency (throughput peaked near 0.5-0.6 on the best stack and fell
beyond ~0.7).

## Tree position

- **Parent handoff:** `methodology` (Methodology: tuning flow, measurement discipline, bottleneck localization),
  under `root`.
- **Child handoffs** (read their README; this file only summarizes them):
  - `capacity-probe-truncation` - Causal capacity probe: synthetic expert truncation on one leg + capped control.
  - `gap-analysis-vs-reference` - Reproduce the stronger reference, then gap-analyze stage by stage.
  - `bottleneck-history` - How the binding stage moved during the campaign.
- **Sub-items covered inline** (tree nodes without their own handoff, see `## Sub-items`):
  - `matched-load-step-time` - Matched-load decode step time (busiest-rank binning).
  - `request-tracing` - PD request lifecycle and request-level tracing.
  - plus this node's own items: five-state verdict, Little's-law residence + closure, pre-allocation-wait gauge,
    evidence protocol, request accounting, "move the bottleneck" confirmation.
- **Cross-links (edges in tree.final.json):**
  - outgoing: `skill -> llm-pd-bottleneck-finder` (the Claude Code skill that encodes the five states, the verdict
    rule and an SGLang log extractor).
  - incoming: `concurrency-sweep` depends-on this node; `tuning-flow` uses it; `measurement-discipline` related;
    `prefill-kv-capacity` measured-by it; `decode-bound-diagnosis` and `decode-frontend-cpu` use it as method;
    `analysis-toolkit` and `node-probes` serve it.
  - incoming to the inline sub-node `matched-load-step-time`: `shape-same-vs-cross-node` and `decode-dpa-vs-dcp`
    measured-by it; `kernel-ab-protocol` related.

## How to run

Commands with placeholders: `items/command`. Scripts: `items/code/` (sampler, residence, busiest-rank binning);
the batch-line tools (`bneck`, `extract_pd_stats`, `step_quantiles`) live in the `analysis-toolkit` handoff.

### Decision guide (which child / sub-item applies when, in order)

| step | situation | use | measured effect on GLM-5.2 |
|---|---|---|---|
| 0 | always, at every operating point | this node: five-state read + Little's-law residence + resource evidence | localized the limiter without tracing; closure within 0.3 s; e.g. q1 C44 -> C52 prefill queue 2.01 -> 5.15 s, KV send 4.54 -> 8.23 s, decode running 12.79 -> 12.69 s (flat) |
| 1 | decode looks binding, TPOT changed, or two decode layouts / kernels are compared | inline `matched-load-step-time` | cross-node TPOT 15.7 vs 12.2-12.7 ms was load, not slower steps (residual +0.08..+0.15 ms); DCP4 vs DPA4 output rate ~1.11 vs ~1.25 tok/ms (-11 %); step p50 tracked the e2e outcome of decode changes on the 4+4 stack (unchanged step -> neutral, raised step -> loss; correlation over ~10 single runs) |
| 2 | a stronger external number exists (teammate kit, vendor CI) | child `gap-analysis-vs-reference` | verbatim reproduction 37,392 vs 37,310 (+0.2 %); our 34,288 gap located in decode pre-allocation wait -> router R2 +6.6 % (36,543) |
| 3 | a capacity limit is suspected and it is unclear which leg | child `capacity-probe-truncation` | prefill-only KV +50.8 % -> 25,905 vs 22,306 (+16.1 %); capped control 22,489 (+0.8 %) -> prefill KV capacity, not MoE compute |
| 4 | a reading must be confirmed | move it: one-leg probe, P:D rebalance or a concurrency step, prediction written first | C80 -> C96 (+20 % lanes) gave +2.3 % req/s, extra requests waited for decode KV (prealloc-wait 0.11 -> 0.59) |
| 5 | server stages add up to far less than client TTFT | inline `request-tracing` + per-process CPU | (second-hand) decode TTFT 31.7 s vs prefill done 2.84 s -> HTTP/TokenizerManager at 99.9 % CPU -> `--tokenizer-worker-num 4` |
| 6 | after every structural win or concurrency change | re-run step 0; child `bottleneck-history` is the worked example | faster decode (step 70 -> 50 ms) moved the queue upstream: prefill queue-req 1.17 -> 2.87 (llr3 -> llr7) |

### Knobs / instruments (no engine knob; these are measurement settings)

| instrument | exact form used on GLM-5.2 | what it gives |
|---|---|---|
| `/metrics` sampler, 5 s | `metrics_sampler.py OUT.tsv DURATION 5 decode=http://<decode-node>:<port> prefill=http://<prefill-node>:<port>` | per-DP gauges: `num_queue_reqs`, `num_prefill_bootstrap_queue_reqs`, `num_running_reqs`, `num_prefill_inflight_queue_reqs`, `num_decode_prealloc_queue_reqs`, `num_decode_transfer_queue_reqs`, `token_usage`, `gen_throughput`, `cache_hit_rate`, host-pool use |
| Little's-law residence | `residence.py TSV DATE HH:MM:SS HH:MM:SS QPS` (window = benchmark "Phase profiling" start/complete; QPS = profiled ok requests / duration) | seconds per request in each stage; mean/max of usage gauges |
| batch-line stats | `Decode batch` lines (one per 40 forwards per DP rank) and `Prefill batch` lines (PP0 for a PP prefill), steady window = skip 10 min, drop last 3 min | per-rank running, token usage, `#prealloc-req` mean and fraction > 0, `#transfer-req`, step ms (= running x accept / gen tok/s), prefill `#queue-req`, `#pending-token`, `#bootstrap-req`, `#inflight-req` |
| stage histograms | `sglang:per_stage_req_latency_seconds{stage,dp_rank}`, `queue_time_seconds`, `kv_transfer_total_mb`, decode `kv_transfer_alloc`; teammate protocol: prefill `queue_time_seconds`, `kv_transfer_bootstrap_ms`, `kv_transfer_latency_ms`, `e2e_request_latency_seconds`; decode `kv_transfer_alloc_ms`, `queue_time_seconds`, `time_to_first_token_seconds`, `inter_token_latency_seconds` | per-request stage time; **difference two snapshots** over the window (histograms are cumulative) |
| resource probe | 1-s GPU use / VRAM / power per leg; per-process CPU of the HTTP/TokenizerManager process, detokenizer, schedulers | is a resource at its limit |
| busiest-rank binning | `busiest_rank_binning.py <ref TSVs> <candidate TSVs>` | matched-load per-token cost and the residual vs a reference curve |
| Mooncake transfer metrics (optional) | `MC_TE_METRIC=1`; sum the per-thread "Transfer Engine Throughput" lines per timestamp | corroborates a transfer verdict |

### Procedure (suggested order; adapt to what you already know)

The steps are a minimum bar for a bottleneck claim, not a checklist to polish: skip what a previous read already
answers, and do not spend tokens on table formatting or trivia. The safety-relevant parts are the closure check and
the two-evidence rule, because wrong readings cost GPU hours on GLM-5.2 (two were withdrawn).

0. Cheap analysis first (no GPU run): read the gauge and queue code paths and any existing logs/metrics listed in
   `## Open directions`, write the candidate stages as named hypotheses, and decide which run would discriminate
   between them. If existing logs already separate them, skip the probe run.
1. Run the real workload at the operating concurrency for the full scored window (3600 s here), with the sampler
   running on both legs. Record client qps, mean ISL, TTFT/TPOT, completed requests.
2. Five-state table (mean / p95 / max per state per rank, steady window): prefill `#queue-req`, prefill
   `#inflight-req`, decode `#prealloc-req`, decode `#transfer-req`, decode `#running-req` vs the per-rank cap.
   Walk the verdict rule (below).
3. Little's-law residences per stage, and the closure check: decode `#running / lambda` vs `e2e - TTFT`
   (GLM-5.2: 0.05-0.28 s), and `TTFT - #transfer / lambda` (0.64-0.97 s = pre-admission + first token). If closure
   fails, fix the window or the gauge before reading anything.
4. Request accounting: place every in-flight request of the closed loop in a stage (decode running, transfer,
   prefill inflight / bootstrap / queue, client think/tool time). It tells you which stage holds the concurrency and
   what a concurrency increase will fill.
5. Resource evidence for the candidate side: GPU busy fraction, KV usage with the pre-allocation queue, per-process
   CPU (exclude known busy-poll processes), step time at matched load. Aim for two direct evidences before calling
   it the bottleneck; with one, call it a candidate.
6. Confirm by moving it: write down the predicted shift, then run a one-leg probe (`capacity-probe-truncation`), a
   P:D change, or a concurrency step. If the jam does not move as predicted, the label was likely wrong.
7. Apply the lever of the binding leg (one variable per run). Re-run steps 2-5 after every structural win and at
   every new concurrency. If about three consecutive kept-or-neutral one-knob changes on that leg each gain less
   than ~2x the noise band (GLM-5.2: < ~2 %), and every ~5 scored runs regardless, step back to step 0 and consider the structural options in `## Open directions`.

### Verdict rule (five states)

| reading | states |
|---|---|
| prefill-bound | prefill input queue deep, prefill outbound shallow, decode running well under its cap |
| transfer-bound | prefill outbound (KV computed, awaiting send / ack) deep; only then is transfer the limiter |
| decode-bound | decode admission (pre-allocation) deep and decode running / KV at its cap; outbound shallow; transfer-in often drops |
| mirage | decode `#transfer-req` high while prefill `#inflight-req` low: decode reserved slots and waits on prefill, not a slow wire |
| front-end bound | server-side stages sum far below client TTFT; HTTP/TokenizerManager process at ~100 % CPU |

**Decision rule.** Spend GPU time only on the knobs of the leg whose queue is non-empty most of the time and whose
resource is at its limit at the operating point. A lever for a non-binding stage that shows no score change is
"non-binding at this point", not "rejected forever"; re-test it after the limit moves.

## Result

All GLM-5.2 numbers use simulated MTP acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.61 for EAGLE 5/1/6, 2.99 for 3/1/4):
throughput only, no correctness claim. Score = AgentX total tok/s per GPU over all P+D GPUs.

### Children: headline results

| child | question | headline | reference | delta | conc | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| `capacity-probe-truncation` | which leg's capacity binds | x8p (prefill 8 experts, prefill KV +50.8 %) 25,905 | q1 22,306 (real model) | +16.1 % | C48 | same-node 1P1D P4D4, TP4/DPA4 both legs | 2026-10-13 | method (prefill KV located) | experiment, n=1 per arm, 4 nodes, non-faithful leg |
| (same) | control | x8pc (8 experts, KV capped back) 22,489 | q1 22,306 | +0.8 % | C48 | same | 2026-10-13 | neutral (control) | experiment |
| (same) | decode leg | x8d2 (decode KV +32.9 %) 23,591 | q1 22,306 | +5.8 % | C48 | same | 2026-10-13 | info | experiment, no control arm |
| `gap-analysis-vs-reference` | why a reference is faster | llr1 (teammate 4+4 kit run unchanged on our nodes) 37,392 | teammate 37,310 | +0.2 % | C80 | 4+4: PP4xTP1 prefill + TP4/DPA4 decode | 2026-10-23 | kept (base of all later runs) | experiment, one run each |
| (same) | located gap -> lever | ppda3 = ppda1 + router R2 36,543 | ppda1 34,288 | +6.6 % | C80 | 4+4 | 2026-10-23 | kept | experiment, single run |
| `bottleneck-history` | how the limit moved | 7 phases P1-P7: decode step -> KV send -> prefill device KV -> transfer stage -> DPA prefill queue -> decode compute + KV -> prefill queue | - | - | C40 -> C104 | same-node -> cross-node 1P1D -> 4+4 | 2026-10-11 .. 10-28 | info | mixed (P0, P7 second-hand) |

### This node's own evidence

| item | value | reference / context | date | status | evidence |
|---|---|---|---|---|---|
| Little's-law closure | decode `#running / lambda` vs `e2e - TTFT`: differences 0.05-0.28 s in 9 windows (C40/C44, fresh and warm; computed from the source table, 6 of the 9 windows shown in Sub-items; the source note says "within 0.2 s") | same-node P4D4 v0.5.21 | 2026-10-12 | info (method validated) | experiment |
| residence vs concurrency, q1 recipe | prefill queue 2.01 / 3.55 / 5.15 s; KV send (inflight) 4.54 / 6.52 / 8.23 s; decode transfer queue 7.04 / 11.02 / 14.95 s; decode running 12.79 / 12.05 / 12.69 s; decode prealloc 0 / 0 / 0.02 s; prefill forward/chunking 2.59 / 3.27 / 3.43 s; prefill cache_hit_rate mean ~0.71 / 0.63 / 0.57; 450 GB host pool >= 99.9 % full after ~49-52 / 31-45 / 28-34 min | C44 / C48 / C52, same-node, HiCache 450 GB | 2026-10-13 | info: limiter upstream of decode | experiment, one run per conc |
| residence C40 -> C44 (warm) | prefill queue 0.97 -> 2.26 s; forward 2.06 -> 3.05 s; KV send 2.95 -> 5.25 s; decode transfer-queue 4.54 -> 8.19 s (residences: e2g A2 C40 -> X1 C44); +4 lanes gave +3 % lambda (1.171 -> 1.207, the source pairs e2j R2 C40 with X1 C44; all C40 warm windows had lambda 1.167-1.181) | same-node | 2026-10-12 | info | experiment |
| decode saturation gauge, prealloc-wait fraction (old stack) | C80 0.11 (43,716) / C88 0.35 (44,233) / C96 0.59 (44,432) | 4+4, llr21 config | 2026-10-26 | info | experiment |
| same, best (K3) stack | C96 0.35 (mean 47,897) / C104 0.58 (48,713; mean of 3 48,204) / C108 0.73 (47,322) / C112 0.90 (45,668) | 4+4, llr35/llr37 stack | 2026-10-27 | info: peak near 0.5-0.6 | experiment |
| same, garble-free settings | C88 0.23 (44,245) / C96 0.42 (42,543) / C112 0.94 (39,475) | llr45 family (overlap off + decode custom AR off; "garble-free" per a teammate's bisect, second-hand, not re-verified here); single runs, and the C104 point was unstable (42,186 vs replicate 37,919) | 2026-10-28 | info | experiment (settings second-hand) |
| confirm by moving: C80 -> C96 | +20 % lanes -> +2.3 % req/s; decode GPU 100 %, KV mean 0.90, prealloc-wait 0.59; prefill GPU 61-81 %; prefill bootstrap-req 0.8 -> 7.2 | llr21 config | 2026-10-26 | info: decode binds at C96 | experiment |
| request accounting at C80 | decode running ~41-46 (10.2-11.6/rank), decode transfer-req ~16-19, prefill inflight ~8.5-9.0, bootstrap 2.35-2.74, queue 3.3-4.0, rest client think/tool time | llr7r (llr7 = reproduced kit + kernel-team decode kernels + custom AR + TOPK_V2=false) | 2026-10-24 | info | experiment, approximate |
| per-token vs per-request gap split | requests decoding ~= output rate x per-token time: S1 (a teammate-kit DPA4 run, C80, 1800 s) 2,351.8 x 0.01831 ~= 43 (measured 39.6); ATOM C72 2,575 x 0.01675 ~= 43 -> the gap is in req/s (2.46 vs 2.63-3.14) and TTFT (5.5 vs 1.5-2.7 s), not per-token | S1 vs ATOM published C72/C96 (context unmatched) | 2026-10-23 | info | inference |
| skill worked example (not GLM) | 1P1D: prefill `#queue-req` max 81, `#inflight-req` 3.5, decode running 39 % of cap -> prefill-bound; 2P1D: `#prealloc-req` mean 97.7 / max 196, running 87 % of cap, `#transfer-req` 7.9 -> decode-bound; throughput ~1.8x | DSv4-Pro 8k/1k on MI355X | 2026-07-15 | info | second-hand (skill text) |

Noise band and replicates: the method numbers are single runs per point unless stated. Same-config replicates on the
4+4 stack spread about 1-2 % (C104 x3: 48,713 / 48,103 / 47,795; mean 48,204); the busiest-rank binning noise floor
was -0.17..+0.13 ms (same-node replicates). The closed-loop mix (mean ISL) moves by > 3 % between runs.

## Environment

See `items/env/environment.md`. Summary: 8 x AMD Instinct MI355X per node; same-node 1P1D P4D4 (one node,
prefill GPU0-3, decode GPU4-7, KV over HIP IPC / XGMI via Mooncake) and cross-node `<prefill-node> -> <decode-node>`
(KV over Mooncake RDMA, one rail per GPU; 4+4 = one PP4xTP1 prefill instance + TP4/DPA4 decode). Model GLM-5.2-MXFP4
at `${MODEL_DIR}` (DSA sparse attention, MoE 256 experts, EAGLE MTP). `${IMAGE}` = SGLang-based ROCm images with local
patches: sglang 0.5.21.dev20261008+g11b1fb21de (same-node and first cross-node phases) and
0.5.22.dev20261018+g8dee3f6bdb (4+4 phases). Bench: InferenceX AgentX, closed loop, 3600 s.

## Watch out

- **A deep queue names a candidate, not a bottleneck.** A teammate's "decode is GPU-bound" reading was wrong: the
  plateau was the single-process HTTP/TokenizerManager at 99.9 % CPU. After that, the rule: TTFT segmentation from
  differenced histograms **and** per-process CPU / GPU KV / step-time evidence before any bottleneck claim; "most
  loaded side" is not "bottleneck".
- **Readings were withdrawn twice on GLM-5.2.** A C40 TTFT decomposition said "prefill/transfer is the critical path";
  busy fractions (decode 0.93-0.96 per DP) showed decode saturated. Do not name a bottleneck from TTFT shares.
- **TPOT and running counts reverse causality in a closed loop.** Slower steps -> longer residence -> more running.
  Higher cross-node TPOT (15.7 vs 12.2-12.7 ms) had identical per-step cost at matched load. Bin by the **busiest**
  DP rank: binning by total running invented a 1.6-2.0 ms/step residual. Two things were NOT shown: that DP ranks step
  in lockstep (consistent with busiest-rank binning fitting best, not verified in code), and that faster cross-node
  transfer is what raised the decode batch (a hypothesis; the confirming matched-concurrency run was not done).
- **"Effective concurrency" must be read with speed** (second-hand): 58.9 at a slow decode and 59.4 at a normal one
  mean different things.
- **Overlapping waits are not additive.** A decode pre-allocation wait shows up on the prefill side as bootstrap
  time (with `optimistic_prefill_attempts=0`, second-hand code read); the same requests are seen from P and D.
- **Gauge traps.** The prefill `num_running_reqs` gauge can hold a stale last-batch snapshot, so prefill phases may
  over-sum. `pending_prealloc_token_usage` is declared but never assigned in this SGLang version (always 0). Decode
  gauges refresh only on decode batches. Histograms are cumulative and include warm-up: difference two snapshots.
  See `metric-semantics`.
- **Busy-poll processes are not signals.** The decode DP controller shows 100 % CPU even idle (NOBLOCK recv loop);
  a blocking-poll patch left step p50 at 42.3 ms and was judged neutral (47,402, -1.7 % vs the C104 mean, single run).
- **KV-send (inflight) residence is ambiguous**: it spans "last chunk sent -> transfer Success"; whether it is wire
  time or waiting for the decode acknowledgement was not established.
- **Closed-loop capacity**: lambda x e2e was only 21-26 requests of 40 lanes at C40/C44 (lanes idle between turns);
  adding lanes can add little lambda and mostly lengthen a queue.
- **The skill's worked example is another model** (DSv4-Pro); its thresholds do not transfer. The pre-allocation
  peak band (0.5-0.6) is empirical for this stack only.
- **Simulated acceptance != correctness.** The 48k stack garbles under real acceptance; its garble-free settings
  peak at a lower concurrency (C88), so re-read the gauges for the configuration you will actually ship.
- **Tracing overhead was never measured** (no on/off A/B); cross-host clocks need offset bounds; take stage durations
  from one process's monotonic clock.

## Open directions

GLM-5.2 readings are priors for a new model, not rules.
- **Not isolated on GLM-5.2:** KV-send (inflight) residence = wire time vs waiting for the decode ack; whether DP
  ranks step in lockstep (busiest-rank binning fits best; not checked in code); whether faster cross-node transfer is
  what raised the decode batch (matched-concurrency run not done); the busiest-DP 5 -> 6 running step jump (+5.1 ms,
  MoE/GEMM tile switch hypothesis, untested); tracing overhead (no on/off A/B); the source of the request-accounting
  surplus over the lane count (subagent records, unknown); the teammate's per-request stage timeline plan (not run).
- **Could flip on another model/hardware (inference):** the pre-allocation-wait peak band (0.5-0.6) and the step-vs-
  running table are stack-specific; with a decode radix cache usable alongside MTP (rejected with EAGLE in v0.5.21,
  ~7.3-8.1 GB re-sent per turn) the transfer/prefill stages would shrink and the binding stage could move; under real
  (not simulated) acceptance the peak concurrency was lower (C88 garble-free settings).
- **If a lever stalls** (several one-knob runs inside the 1-2 % band): re-read the five states, then consider a
  structural change instead of another knob: P:D ratio / instance count (`shape-pd-ratio-instances`,
  `deployment-shape`), decode layout DPA/DCP (`decode-dpa-vs-dcp`), prefill parallelism (`prefill-pp4-tp1`),
  async CPU KV tier (`async-cpu-tier`), decode prefix reuse (`context-resend-decode-radix`), router admission
  (`router-r2-decode-demand`), or items from `case-open-items`. Keep some budget for such exploratory runs.
- **Cheap analysis before a GPU run on a new model:** read the queue lifecycle in SGLang `disaggregation/prefill.py`
  and `disaggregation/decode.py` (module docstrings, the prealloc/transfer queues), the gauge writer
  `metrics_reporter.py` (stale prefill `num_running_reqs`, unassigned `pending_prealloc_token_usage`), and the
  decode-radix/EAGLE gate in `disagg.py` (open them with LSP/serena). Search upstream issues/PRs for the counter
  names and "disaggregation prealloc" / "decode radix cache speculative" (this node's evidence cites no upstream
  issue; analysis-first examples from the campaign (see `dcp-pack-fix`, `decode-frontend-cpu`): the DCP pack fix located 91 % of send time in the GPU pack by
  send-boundary instrumentation, the tokenizer plateau was found from histogram differences + process CPU).
  Read existing `/metrics` TSVs, batch lines and differenced histograms. If closure holds and one state is deep with
  its resource at the limit, the localization run is unnecessary; go to the lever. If two candidates remain, the
  decisive experiment is a one-leg probe or concurrency step with the predicted shift written down.

## Mechanism (evidenced)

- Code read (upstream SGLang `disaggregation/prefill.py`, `decode.py` module docstrings): prefill Bootstrap ->
  Waiting -> Inflight; decode Prealloc -> Transfer -> Waiting -> Running. Only transfer + waiting + running hold decode
  KV; prealloc holds none. Coupled pairs: prefill `#bootstrap-req` <-> decode `#prealloc-req`, prefill
  `#inflight-req` <-> decode `#transfer-req`.
- Skill text (a code read recorded in the `llm-pd-bottleneck-finder` sglang sub-skill, not re-verified in this
  handoff): Mooncake PD transfer is a WRITE from prefill into decode memory, so the outbound backlog lives on prefill
  (`#inflight-req`) and the inbound gauge on decode (`#transfer-req`).
- Experiment: Little's-law residences close against client latency (0.05-0.28 s); in the closed loop the decode KV-holding
  set saturates and overflow lands in the pre-allocation queue (T2 sweep below).
- Not established: why faster decode moved the queue upstream (observation); why decode KV is worth less than prefill
  KV on this workload (decode never retracted; observation).

## Sub-items

### Five states, verdict rule and the transfer cross-check (method) [agnostic]
Source: the `llm-pd-bottleneck-finder` skill (engine-agnostic) and its SGLang binding. SGLang counters per DP rank:
prefill `#queue-req` (state 1), `#bootstrap-req` (handshake), `#inflight-req` (state 2, KV computed being written to
decode), decode `#prealloc-req` (3), `#transfer-req` (4), `#running-req` (5, vs the DP-adjusted `max_running_requests`,
printed second in `server_args`), `#retracted-req` (should be ~0). The decisive transfer check is state 2: shallow
across every load level and P:D configuration means the transfer path (hardware and library) is not the limiter, no
matter what the bandwidth number says. The skill's script drops server_args lines (they contain the counter
substrings) and filters to steady state (`--run-min`, default 15 running).

GLM-5.2 illustration (T2 sweep, same-node P4D4, 2026-09-20; per rank): the decode KV-holding set (transfer + queue +
running) went 5.58 -> 10.60 -> 12.58 -> 12.16 from C40 -> C56 -> C72 -> C96 (flat from C56), running fell 3.87 -> 1.72,
transfer rose 1.71 -> 10.43, prealloc 0 -> 14.58, token usage 0.432 -> 0.833: the cap was consumed by requests still
receiving KV, so decode compute idled while no decode `#queue-req` built up.

### Little's-law residence and closure (tool) [agnostic]
residence(stage) = mean over 5-s samples of (sum over DP ranks of the gauge) / lambda; lambda = profiled ok requests /
duration. Phases: prefill `num_queue_reqs`, `num_prefill_bootstrap_queue_reqs`, `num_running_reqs`,
`num_prefill_inflight_queue_reqs`; decode `num_decode_prealloc_queue_reqs`, `num_decode_transfer_queue_reqs`,
`num_queue_reqs`, `num_running_reqs`. Validation table (same-node v0.5.21, C40/C44; 6 of the 9 windows; e2g/e2c/e2b4/X1 are
runs of that round, A1 fresh / A2 warm):

| window | tok/s/chip | lambda req/s | TTFT mean s | e2e s | #run / lambda | e2e - TTFT | #transfer / lambda |
|---|---|---|---|---|---|---|---|
| e2g A2 C40 warm | 22,114 | 1.181 | 5.30 | 17.60 | 12.14 | 12.30 | 4.47 |
| e2c C40 warm | 21,696 | 1.167 | 5.61 | 18.13 | 12.47 | 12.52 | 4.75 |
| e2b4 C44 fresh | 20,347 | 1.141 | 9.01 | 23.07 | 14.19 | 14.06 | 8.35 |
| e2c C44 fresh | 20,524 | 1.151 | 8.03 | 22.82 | 14.51 | 14.79 | 7.19 |
| e2g A1 C40 fresh | 19,640 | 1.100 | 7.61 | 21.74 | 13.91 | 14.13 | 6.89 |
| X1 C44 warm | 21,773 | 1.207 | 9.02 | 20.66 | 11.78 | 11.64 | 8.35 |

The same identity was checked by a teammate from the other direction (second-hand, P8D8 C80, v0.5.19): cohort
demand = sum of per-request stage seconds / 3600 vs the sampled gauge: prefill waiting 14.948 vs 14.966, decode
transfer wait 25.255 vs 25.271; at C112 prefill waiting 58.021 vs 58.433. Later on our own stack the TTFT split
queue / run / inflight summed to TTFT within ~2 s.

### Decode pre-allocation-wait fraction as the saturation gauge (method) [agnostic]
Fraction of decode batch-line samples with `#prealloc-req > 0`, per DP rank (`bneck`). Values and scores in the Result
table. Read it with qps and decode KV usage; the stricter view is prealloc > 0 **and** usage >= 0.85. It also
includes handshake waits.

### Evidence protocol for a bottleneck claim (method) [agnostic] (teammate, second-hand)
(1) Difference the Prometheus histograms over the window (list in "Knobs"); (2) per-process CPU of
HTTP/TokenizerManager, detokenizer, schedulers, plus GPU KV usage and step time. A side is the bottleneck only if
its resource is at its limit (KV full, ITL at its constraint, process CPU saturated, queue growing). Do not move test
points or conclude while two evidences contradict. Example of backpressure (second-hand, 3P1D): prefill arrival ->
done grew 3.11 -> 5.60 s from C144 to C176 (queue +0.65, bootstrap +0.93, transfer +0.22, compute +0.69 s) while decode
alloc wait went 0.01 -> 0.97 s with KV > 90 % for 38 % of the time: low prefill GPU use and rising prefill latency are
compatible when decode back-pressures through bootstrap.

### Request accounting in a closed loop (method) [agnostic]
Sum the per-stage gauges and compare with the concurrency (llr7r numbers in Result). The sum can exceed the lane
count; the trace contained subagent records, so subagent requests are a possible source (unknown).

### Confirm by moving the bottleneck (method) [agnostic]
Strongest evidence is cross-config: in the skill's example adding a prefill instance moved the jam from prefill input
(max 81 -> 72) to decode admission (mean 97.7, max 196) with running 87 % of cap, and throughput rose ~1.8x (not
GLM data). On GLM-5.2: the one-leg probe (`capacity-probe-truncation`), the C80 -> C96 step (extra requests waited
for decode KV), and the llr3 -> llr7 decode speed-ups (prefill queue grew). Write the predicted shift down first.

### `matched-load-step-time` - Matched-load decode step time (busiest-rank binning) (method) [agnostic]
Why: in a closed loop, faster upstream stages raise decode running counts, so TPOT rises without any slower kernel.
How: from the 5-s series (or decode batch lines), take the token-weighted per-token latency proxy
`sum(running) / sum(gen_throughput)` (agreed with client ITL within ~0.2 ms), bucket samples by the **busiest** DP
rank's running count, apply a reference run's per-bucket curve to the candidate's load distribution, report the
residual (`items/code/busiest_rank_binning.py`). Steady window: skip the first 10 min of activity, last 2 min.

| measurement | numbers | evidence |
|---|---|---|
| cross-node g4x1 vs same-node idxf1a/b/c (C56; g4x1 = cross-node 1P1D P4D4 run, idxf1 = same-node runs) | busiest-rank bins [3,5) 9.0 vs 8.9-9.1; [5,7) 11.1 vs 10.6-11.1; [7,9) 12.8 vs 12.5-12.7; [9,12) 16.0 vs 15.4-16.0; [12,16) 18.6 vs 18.2-19.2 ms; predicted vs actual 15.18 vs 15.32 (A1, +0.15), 15.46 vs 15.54 (A2, +0.08); noise floor -0.17..+0.13 | experiment |
| where the ~40 client in-flight requests sat | cross-node decode 23.1 / 22.7, transfer queue 15.8 / 16.4, prefill inflight 4.95 / 5.05 vs same-node 14.5-16.0 / 24.3-26.4 / 14.3-16.2 | experiment |
| log step time | mean step 50.3 vs 39.7-40.1 ms, ratio 1.27 = TPOT ratio | experiment |
| same-node C40 regression (e2c40) | busiest-DP running 3/4/5/6/7/8 -> 33.9/36.0/37.9/43.0/45.1/46.2 ms; vs this curve e2e/e2f were ~4-5 ms (~10 %) slower at equal load, A2 at parity, A1 +7-12 %; the 5 -> 6 jump (+5.1 ms) was hypothesised as a MoE/GEMM tile switch (M 120 -> 144 rows), untested | experiment (hypothesis untested) |
| step p50 by running bucket, DCP4 vs DPA4 (same-node C40) | DCP4 r4 A2 running 9-16 / 17-24 / 25-32: 50.7 / 67.0 / 76.4 ms (p90 61.2 / 73.5 / 81.3); r5b A1 47.4 / 57.3 / 66.6; DPA4 22k baseline per DP ~37 (p90 ~48) at 1-8 running per DP. Teammate kit C80 (second-hand): S1 DPA4 per DP 1-8 42.8, 9-16 67.3, 17-24 72.4; S2 DCP4 group 1-8 28.4 ... 41-64 78.9 ms. A DPA bucket counts one rank, a DCP bucket the whole group: same bucket != same node load, so compare by output rate (row above) | experiment / second-hand |
| decode output rate (same 4 GPUs, same-node C40) | DPA4 14.3 running at 40.9 ms/step per DP -> ~1.25 tok/ms; DCP4 r4 18.75 at 61.2 ms -> ~1.11; DCP4 r5b 16.7 at 52.7 ms -> ~1.14 (DCP4 ~9-11 % less) | experiment (from means) |
| transfers do not slow the step (DCP4, same-node) | running 16-19: 60.8 ms with transfers in flight (n 190) vs 62.1 without (n 72); 20-23: 68.2 (n 206) vs 68.9 (n 95) | experiment |
| step p50 as attribution metric (4+4, C96) | 55.3 (llr24) -> 44.6 (MTP K3) -> 43.3 (draft FP8) -> 42.1 (GEMM retune) -> 42.3 ms (stack); unchanged step = neutral e2e (MLA bmm configs 55.4, local-control broadcast 42.5, DP-controller poll 42.3); raised step = loss (dp-lm-head 43.0, -3.1 %; fused decode indexer 43.1, -1.5 %) | experiment |
| step vs busiest-rank running as a control (teammate, six prefill-only C104 runs) | @8 32-33, @12 39, @16 42-43, @20 48, @24 51-52, @28 54 ms in all six | second-hand |
| step-time regression model (teammate, 2P1D v0.5.21) | ms ~ 22.1 + 3.5 x busiest ctx(M) + 0.38 x total running + 0.20 x total ctx(M); actual/model ratio as drift detector (1.157, 1.086, ~1.0) | second-hand |
| per accepted token across stacks (teammate) | step = ITL x AL; per accepted token = step / AL; at ~7 running/card 13.9 vs ATOM 15.4 ms (at ~15: 22.4 vs 20.4 ms, assuming balanced load for ours); the teammate attributes the real 2x gap to DP imbalance (busiest 1.6-2.4x mean); low-load floor 30-34 ms/step vs 16-22 ms TP4 elsewhere | second-hand, inference |
| output tok/s per decode GPU (our analysis of published numbers) | batch x AL / step / decode GPUs at ~B40: ATOM 748 vs S1 543 vs S2 461-505 | inference (context unmatched; assumes ATOM ITL = our TPOT) |

Rules: compare layouts by decode output rate (running x accept / step per decode GPU group), not by TPOT or step
time; with DP attention normalize by the busiest rank; with DCP vs DP compare at equal total decode-group load; a
prefill-only change that alters the step-vs-batch table is not single-variable.

### `request-tracing` - PD request lifecycle and request-level tracing (method) [agnostic, SGLang names]
Lifecycle (our code read of upstream SGLang; plus a teammate's end-to-end read, second-hand): the router picks a
prefill rank and a decode rank; decode puts the request in its prealloc queue and admits it when request slots,
metadata slots and the KV budget for the **full input KV** allow; with `optimistic_prefill_attempts=0` prefill waits
for that bootstrap before the request enters its waiting queue; prefill sends KV per chunk, the last chunk with
metadata enters the inflight queue; prefill sees Success -> releases KV; decode commits -> waiting -> running. Three
different prefill waits: bootstrap (decode not ready), queue (before first execution), inter-chunk gaps (forward
envelope).

| item | numbers | evidence |
|---|---|---|
| TTFT decomposition from server timeslices (same-node C40, the 21,696 run) | queue 1.10 s (21 %, p50 5 ms, tail-heavy), bootstrap 0.02, compute 2.28 s (43 %), KV transfer 1.91 s (36 %); sum 5.31 vs client TTFT 5.61 s; 7.78 GB per request (whole prompt KV, decode radix cache rejected with EAGLE in v0.5.21) -> 4.1 GB/s effective vs 58 GB/s for one 64 MiB GPU-GPU copy | experiment |
| request-level tracing (teammate, P8D8 v0.5.19) | `--enable-request-time-stats-logging --enable-trace --trace-modules request,mooncake`, async OTLP; join client -> P -> D by client RID + bootstrap room (P and D trace ids differ); 9651/9651 C80 requests fully paired (99.886 % of sent) | second-hand |
| tracing-kit gaps (teammate review) | ten gaps: warm-up/drain pollution, no request join, cache event != lookup time, allocation without reason, unverified transfer span semantics, a "routed rank" field that held another rank, parser failures swallowed by `|| true`, collector restarts between points, no time evolution, hard-coded nodes/paths | second-hand, code read |
| 150-s histogram difference + process CPU (teammate, 3P1D C176) | prefill arrival -> KV done 2.84 s (queue 0.28, bootstrap 0.58, transfer 0.47 s; 6.4 GB per request), decode alloc/queue ~0, yet decode TTFT 31.7 s; decode HTTP/TokenizerManager 99.9 % CPU, schedulers ~190 %, detokenizer 2 % -> `--tokenizer-worker-num 4` | second-hand |
| next-layer instrumentation (teammate plan, P8D8 C144, not executed) | record per request decode-bootstrap start, prefill start/done, transfer submit/done, decode running before choosing an intervention; then single-variable interventions (decode KV capacity, prefill worker, bootstrap timer) re-checked at a lower concurrency; explicitly not recommended without an A/B: raising max_running_requests, enlarging CUDA graphs, blaming a single NIC, adding prefill without watching decode KV | open (plan, second-hand) |

Pairing matched requests across runs is covered in `judge-beyond-score`.

## Sources

- Skill `llm-pd-bottleneck-finder` (SKILL.md and sglang sub-skill): five states, verdict rule, worked example.
- Pack-up v0521-cap-c44c48 (2026-10-13): REPRODUCE §4 (sampler, residence), research note R2 §1, §4, §5,
  results/analysis q1 residence C44/C48/C52, scripts/tools (sampler, residence).
- v0521 CONCLUSIONS (2026-10-14) §2; ledger working-process 2026-10-13.
- Pack-up v0521-baseline-xnode-g3g4 (2026-10-22): TPOT analysis 2026-10-21, tpot_proxy_binning script.
- Pack-up v0521-1p1d-agentx-c44 (2026-10-12): working_process R031/R032/R041/R051, decode_stats.
- Pack-up dcp4-pd (2026-10-22): ANALYSIS §3, PD vs mixed decode diff §2.
- Pack-ups llrepro-c96-bottleneck (2026-10-26) README and bneck script; llrepro-c104-conc (2026-10-27) README;
  llrepro-k3-fp8-gemm-mem (2026-10-27) README "Decode state"; llrepro-atomdyn-tune (2026-10-25) llr7r REPORT §5.
- Optimization ledger (OPT_LEDGER) rows 24-52.
- ATOM/Dynamo-vs-SGLang analysis (2026-10-23), measured-gap section.
- SGLang queue-logic notes (2026-09-20) §1, §3 (T2 sweep).
- Teammate notes: 3P1D tuning plan (protocol 10-14) and result §3.2, §4.6, status 2026-10-13; P8D8 tracing kit README,
  reassessment, recovery-and-findings §6.1, scheduling Q&A §6.2/§7.1/§8.4; P8D8 C144 RCA §14-15; 2P1D result §2.12;
  GB300 ATOM PD analysis §4; prefill-opt C104 analyzer outputs.
