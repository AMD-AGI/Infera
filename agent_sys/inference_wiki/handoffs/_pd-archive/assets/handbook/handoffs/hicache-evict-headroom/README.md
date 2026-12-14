# Eviction headroom (E1) and the write-back fence

## Purpose

This node covers one prefill-side lever and the diagnosis behind it. It applies to an SGLang prefill that uses
HiCache (host KV tier) with `--hicache-write-policy write_back` and a device KV pool that runs full, so the prefill
has to evict nearly every step. Transferability: **[agnostic]** for any SGLang deployment with HiCache write_back and
a saturated device pool, regardless of model. The patch itself is specific to the SGLang v0.5.22 unified radix
cache (`unified_radix_cache.py` `evict_for_alloc`). The fence analysis (E2) depends on the attention type: the fence's
code comment names only SWA (code read), so removing it is only a candidate for models without SWA.

What was found (a teammate's experiments on the GLM-5.2 4+4 stack, second-hand for this knowledge base):

- The prefill GPU was only 52-54 % busy. The scheduler thread spent about 35 % of its time blocked in
  `hipEventSynchronize` inside HiCache `writing_check`, and most of that time was inside `evict_for_alloc`.
- Mechanism (code read of v0.5.22): a write_back eviction backs the victims up device-to-host. Before that copy
  runs, the D2H stream waits on the forward stream (the "write fence"), so each eviction waits for the running
  forward to finish. The eviction frees only the shortfall, so the pool is full again on the next step. Result:
  about one eviction per step, and the fence is paid on every step.
- **E1** (`SGLANG_EVICT_HEADROOM_TOKENS=524288`, a default-off patch) makes each eviction free at least 512K
  tokens. Evictions dropped from 1.16 to 0.11 per step for the same evicted volume. The prefill beat median went
  381 -> 328 ms, and the AgentX score went 48,360 -> 49,807 / 49,631 tok/s/GPU (+3.0 % / +2.6 %, mean +2.8 %) at
  C104.
- **E2** (`SGLANG_HICACHE_NO_WRITE_FENCE=1`, remove the fence for non-SWA models) was prepared and never measured.
  The teammate later dropped it: the fence wait is only about 13 % of one eviction (anatomy below).

Takeaway for a new model: if the prefill GPU is underused and the device pool is full, look at the scheduler
thread's blocking calls before tuning kernels. If evictions show up there with a large fixed cost per call, evict in
bigger batches so that cost is paid rarely. Then check that the change stays correct with a capacity-stressed gate.

## Tree position

- Parent handoff: `hicache` — Prefill HiCache (host KV tier).
- Ancestors: `prefill-kv-capacity` (Prefill device KV / prefix-cache capacity as the lever) -> `prefill` (Prefill
  leg) -> `root`.
- Child handoffs: none (leaf).
- Sub-items covered inline (no separate handoffs): scheduler-thread diagnosis (write fence), eviction anatomy,
  the E1 patch, the E1 run family with host-tier size variants, the E1 correctness gate, E2 (no write fence).
- Cross-links (tree edges):
  - `related -> pp-lockstep-bubbles`: the PP4 prefill is a lockstep ring, so a stall on any stage becomes idle time
    on every stage. After E1 the remaining idle time is mostly ring and communication waits plus an early-send
    `.cpu()`.
  - `stacks-with -> hicache-size`: host-tier size (HC300 / HC500) was measured with E1 on top. HC500 + E1 was the
    best score, but HC500 is over the InferenceX DRAM budget.

## How to run

Knobs (prefill only; the decode is not touched):

| Knob | Value used | Meaning |
|---|---|---|
| `SGLANG_EVICT_HEADROOM_TOKENS` | `524288` (E1); `65536` in the capped-pool gate | If an eviction asks for `0 < n < headroom` tokens, evict `headroom` tokens instead. Default 0 = off. Needs the patch `items/code/evict-headroom.patch`. |
| `SGLANG_HICACHE_NO_WRITE_FENCE` | `1` (E2, not measured) | Skip `device_to_host_stream.wait_stream(write_fence_stream)` in `start_writing`. Only safe without SWA (see Watch out). Needs `items/code/no-write-fence.patch`. |
| `--hicache-size` | 250 (stack default), 300, 500 GB per rank | Host tier size; a separate lever (`hicache-size`), measured here together with E1. |
| `--max-total-tokens 300000` | gate only | Caps the prefill device pool so a small correctness test evicts all the time. |

Suggested procedure (`items/command` has the commands; adapt the order to your stack). Steps 1-3 are cheap and
cost no scored GPU run; a scored run (step 5) is worth its hours only when they point at eviction. The checks
below are a minimum bar, not a checklist to polish.

1. **Analyze before spending GPU hours.** Read the eviction path in the engine you actually run (see
   "Open directions" for the functions and upstream PRs) and confirm whether eviction still frees only the
   shortfall and whether the D2H backup still waits on the forward stream. If your build already over-evicts or
   batches the backup, E1 is likely redundant (inference) and the scored run can be skipped.
2. **Check that eviction is the problem.** Scrape prefill `/metrics` at the end of a scored run and compute per
   pp_rank: `sglang:eviction_duration_seconds_count` / steps, `_sum` / `_count` (average ms per eviction), and
   `sglang:evicted_tokens_total` / steps. Steps = `prefill_effective_tokens_total{mode="input"}` / chunk size. On
   GLM-5.2 the signature was about 1 eviction per step, 1,686 s of eviction time on PP0 in a ~5,000 s deployment,
   and host_used = host_total (the host tier was full too).
3. **Find what the scheduler blocks on.** Take a torch-profiler trace of the prefill: `POST /start_profile` with
   `num_steps` 30-120, activities CPU+GPU, `record_shapes` on, taken after warmup at the scoring concurrency. In the
   scheduler thread, list the blocking runtime calls (`hipEventSynchronize`, `hipMemcpyWithStream`) by Python call
   site, and the wall time of the named loop phases. If `writing_check` under `evict_for_alloc` dominates, the
   write fence is on the path.
4. **Apply E1.** Mount the patched `unified_radix_cache.py` into the prefill container only, and set
   `SGLANG_EVICT_HEADROOM_TOKENS`. On GLM-5.2, 512K tokens was about 5 % of the per-rank device pool (about 10.7M
   tokens); only 512K was measured (1M was dropped untested). For a new model (rule of thumb, inference from this
   one point): a few percent of the pool and well above the largest single allocation (the chunk size).
5. **Measure.** Run a full scored run (3600 s, same concurrency, full stack restart). Then read the counters again:
   evictions per step should drop by roughly the headroom / shortfall ratio while evicted tokens per step stay the
   same. Also read the prefill beat median / p90, uncached prefill tok/s, the waiting queue, TTFT and the score.
   ITL/TPOT should stay flat unless the faster prefill pushes more load onto the decode (with HC500+E1 it rose
   15.1 -> 15.7 ms).
6. **Gate correctness.** Use the same patch with `--max-total-tokens 300000` and headroom 64K (above the 8K chunk,
   below the pool). Run smoke, a 200-question probe, and two identical 16k x 128 long-context passes; the second
   pass loads back from host the prefixes the first pass evicted. Run the identical gate **without** the patch as
   the control, because a capped pool can expose garbling that is already there.
7. **Replicate** the performance run when the gain is close to the noise band (0.4-1.9 % on GLM-5.2).

Decision rule the teammate used: keep if the score gain replicates outside the run-to-run band, the eviction
counters move the expected way, and the gate result with the patch equals the control. Keep the correctness part:
do not add the patch to a committed config or an upstream PR before the gate passes. If E1 lands inside the noise
band, do not grind on headroom sizes; re-diagnose the binding stage (see "Open directions").

## Result

All runs are the teammate's (second-hand), on the llr37-v3 stack. llr37 is our best stack run (llr35 stack at C104);
"v3" adds the teammate's PP chunk-wait prefill patch, which fixes a long-context correctness problem. Shape: 4+4,
one prefill instance TP1xPP4 on 4 GPUs -> decode TP4/DPA4 on 4 GPUs of another node. C104, 3600 s scored window,
full stack restart per run, simulated acceptance length 2.99. Reference = llr37-v3 base 48,360 tok/s/GPU; our three llr37 runs
(without v3, on a different node pair) 48,713 / 48,103 / 47,795, mean 48,204 (spread 1.9 %). The v3 base (48,360) is a single run on another node pair. No same-node v3-on/off A/B
exists, so the throughput cost of v3 is not measured. The two numbers are within node-to-node spread. Evidence class: experiment (second-hand).

| Run | Change vs base | tok/s/GPU | delta | qps | requests | TTFT p50 / p90 / mean (s) | ITL p50 (ms) | beat p50 / p90 (ms) | evictions/step, avg ms (PP0) | Date | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base (llr37-v3) | none (HiCache write_back 250 GB/rank) | 48,360 | ref | 3.206 | 11,624 | 6.23 / 14.74 / 8.97 | 15.1 | 381 / 940 | 1.16, 140 | 2026-10-27 | reference |
| E1 | headroom 512K | 49,807 | +3.0 % | 3.270 | 11,858 | 5.32 / 12.50 / 7.56 | 15.3 | 328 / 820 | 0.11, 456 | 2026-10-27 | kept (by the teammate) |
| E1-r2 | replicate of E1 | 49,631 | +2.6 % | 3.267 | 11,852 | 5.69 / 13.87 / 8.04 | 15.4 | 323 / 836 | 0.11, 459 | 2026-10-28 | kept (replicates; mean +2.8 %) |
| HC500 | host tier 500 GB/rank, no E1 | 49,909 | +3.2 % | 3.312 | 12,006 | 4.78 / 13.36 / 7.19 | 15.4 | 382 / 917 | 1.20, 115 | 2026-10-27 | info: over DRAM budget |
| HC500+E1 | both | 50,574 | +4.6 % | 3.335 | 12,100 | 4.67 / 12.87 / 6.70 | 15.7 | 326 / 898 | 0.12, 392 | 2026-10-28 | info: best, over DRAM budget |
| HC300+E1 | host 300 GB/rank + E1 | 49,583 | +2.5 % | 3.285 | 11,913 | 5.61 / 14.04 / 7.84 | 15.4 | 332 / 869 | 0.11, 467 | 2026-10-28 | neutral: -0.4 % vs E1 49,807 at 250 GB (-0.3 % vs the E1 mean 49,719) |
| E2 (no write fence) | `SGLANG_HICACHE_NO_WRITE_FENCE=1` | not run | - | - | - | - | - | - | - | 2026-10-27 | open / dropped |

The beat columns are the prefill full-chunk beat percentiles from the beat analysis (base 381 / 940; the
pp_stage_times PP0 beat with a non-empty queue is 379.5 / 939.9). Noise band: scores of identical runs on this
stack differed by 0.4 % (E1 vs E1-r2) and by 1.9 % (our three llr37 runs, 48,713 / 48,103 / 47,795, mean 48,204). Replicates: E1 has 2
runs; every other row is a single run.

Counters (prefill `/metrics`, whole deployment, PP0):

| Counter | base | E1 | E1-r2 |
|---|---|---|---|
| evictions (per step) | 12,005 (1.16) | 1,153 (0.11) | 1,200 (0.11) |
| eviction time total / avg | 1,686 s / 140 ms | 525 s / 456 ms | 550 s / 459 ms |
| evicted tokens per step | 57K | 58K | 61K |
| load-back tokens per step | 50K | 51K | 53K |
| uncached prefill tok/s | 15,076 | 15,624 | 15,522 |
| prefill waiting mean / bins with a queue | 6.27 / 82 % | 4.92 / 78 % | 4.94 / 78 % |
| decode running total median | 47 | 50 | 50 |

Base eviction totals on the other stages: PP1 1,492 s, PP2 1,693 s, PP3 1,329 s. With E1: PP1 355, PP2 409,
PP3 381 s. Host tier full in every run (21.7 / 21.7M tokens at 250 GB, 26.0 / 26.0M at 300 GB, 43.4 / 43.4M at
500 GB). Full per-run tables: `items/result/runs.md`.

How to read it: E1 evicts the same token volume with about 10x fewer calls, each about 3x longer. The prefill beat
median drops 14 % and TTFT drops, while ITL stays at 15.1-15.4 ms (decode unchanged). HC500 helps through more
host hits, not a faster beat (beat median unchanged at 382 ms). With both levers on, prefill gets faster and decode
starts to fill (decode running 47 -> 52, ITL 15.1 -> 15.7 ms), so the two gains only partly add up (+4.6 %, not
+6 %).

## Environment

- Hardware: 2 nodes with 8x AMD MI355X each (288 GB HBM per GPU). Prefill on 4 GPUs of `<prefill-node>`, decode
  on 4 GPUs of `<decode-node>`. KV over Mooncake RDMA (8 ionic NICs per node). Host DRAM on the prefill node about
  2.75 TB (the limit on host-tier size).
- Software: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches). Prefill mounts the teammate's PP
  chunk-wait patch v3 (`disaggregation/prefill.py`) and, for E1, the patched `mem_cache/unified_radix_cache.py`.
  Decode mounts a kernel overlay and tuned aiter BF16 GEMM CSVs (unchanged across these runs).
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`): DSA (sparse attention with an indexer), MLA latent KV, MoE, MTP. No SWA.
  KV per token on host: 11,520 B (20 layers x 576 B per PP rank). The DSA indexer host pool adds about 23 % on top
  of `--hicache-size`.
- Workload: InferenceX AgentX scenario (aiperf `inferencex-agentx-mvp`, public trace dataset), C104, 3600 s.

Details: `items/env/environment.md`.

## Watch out

- **Second-hand, single-shape evidence.** One teammate, one stack (PP4 prefill, 4+4), one concurrency (C104),
  one model. E1 has 2 runs; every other variant has 1. The gain was not measured on our own best stack.
- **Simulated acceptance (2.99) is not correctness.** The 0 failed requests in the performance runs only show
  that requests completed. The E1 gate is the only correctness evidence.
- **The gate "failed" by its own rule, and the control failed the same way.** With the pool capped at 300K tokens,
  E1 gave 4 garbled answers out of 200 probes (accuracy 0.975). The control without E1 gave 4 garbled answers and
  6 bad starts (0.965). Long-context passes were clean in both (needle 63/64, long-prefix GSM8K 62/63 for E1). The
  garbled question ids differ between the runs. All 4 E1 garbles share one signature: the first word ("The", from
  the prefill) is fine and the output breaks from the second token on (decode reading the transferred KV), running to
  the 16K cap. The teammate's reading is that E1 adds no new error and that the
  garbling is a separate bug that the capped pool exposes in v3 (the uncapped v3 reference had 0 garbled in 1,319
  probes). That bug is not resolved; one hypothesis is early-send reading cached-prefix pages that get reused
  while the pool is tight. Mechanism not established.
- **"35 % of scheduler time in eviction" is idle attribution, not the critical path.** A 4-stage trace taken
  after E1 (87 aligned steps) shows that the delays each stage causes itself add up to about 241 ms/step, roughly
  the idle time of each stage. In a lockstep ring every delay ends up as idle time on every stage. After E1,
  eviction mostly happens while a stage is already waiting for upstream. So on the PP0 trace after E1, eviction
  still takes 35 % of the idle time (12 evictions of about 610 ms each; the same notes also give 6,300 ms / 12 =
  about 525 ms for these calls, and the two figures are not reconciled), but it is no longer the main critical-path
  cost. The remaining big items are launch blocking from an early-send `.cpu()` and sends blocked by downstream
  (see `pp-lockstep-bubbles`).
- **E2 is not measured, and the record about it changed over time.** On 10-27 night it was left for the user to
  decide (sites ready, gate script ready). The 10-28 morning eviction anatomy showed that the fence wait is about
  70 ms of a ~525 ms eviction (about 13 %), and the teammate then dropped E2. The safety argument (the fence's code
  comment names only SWA; GLM-5.2 has none; victims have lock_ref 0) is a code read only. For a model **with SWA**
  the fence is required; do not remove it.
- **Headroom size.** The 1M variant was dropped untested (estimated at most +1 %). The gate used 64K because the
  headroom must stay below the capped pool. A headroom close to the pool size makes the padded target unreachable.
- **HC500 is not deployable under the InferenceX DRAM budget** (1,499 GB per 4-GPU server at dram-utilization 1.0;
  500 GB/rank x 4 x 1.23 indexer factor = about 2.46 TB). The largest in-budget size is about 300 GB/rank, and
  HC300+E1 was no better than E1 at 250 GB. A 500 GB host tier also added about 25 min of startup (pinning) and
  about 35 min before GPU memory was released at teardown.
- **Counter scope.** `/metrics` counters cover the whole deployment lifetime (warmup included), not just the
  scored window. Per-stage eviction totals differ (PP0 1,686 s vs PP3 1,329 s), so compare the same stage.
- **Trace artifacts.** The ROCm profiler sometimes records end times that are too late for main-stream ops. Clip
  each op at the start of the next op on the same stream before calling something a stall. On PP2/PP3 the
  profiler span is much longer, so compare absolute ms there, not percentages.
- Open: batched backup per eviction (one submit and one sync for all victims; "E3"), background pre-backup below a
  free-page watermark, and the upstream PR for E1 as a default-off env. None of these was measured. E3 was demoted
  after the 4-stage trace.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this node:
- E2 (no write fence) never ran; E3 batched backup (one submit + one sync per eviction, the ~240 ms serial-sync
  share) and background pre-backup below a free-page watermark were proposed, not built. Headroom 1M untested;
  only 512K measured. E1 never measured on our own best stack, at another concurrency or without PP4.
- The capped-pool garble (4/200 with and without E1) is unexplained; early-send reading reused cached-prefix
  pages is one unverified hypothesis.
Conditions under which the conclusion could flip (inference): no PP lockstep ring (the 35 % idle attribution was
overstated under PP), a device pool that is not saturated (no per-step eviction), write_through instead of
write_back, a model with SWA (the fence is then required), or an engine build that already batches the backup.
If this lever stalls: after E1, the PP0 critical path was the early-send `.cpu()` and downstream-blocked sends
(`pp-lockstep-bubbles`, E4 no early send, open); host-tier size is capped by the DRAM budget (`hicache-size`);
structural options are an asynchronous CPU KV tier (`async-cpu-tier`, ATOM Infera PR #209), decode prefix reuse
(`context-resend-decode-radix`), and the P:D ratio / instance count (`shape-pd-ratio-instances`).
Cheap analysis before a GPU run on a new model:
- Code (open with LSP/serena): `unified_radix_cache.py` `evict_for_alloc` / `_evict_components` /
  `_execute_and_commit_kv_backup`; `cache_controller.py` `writing_check` / `start_writing`; `allocator/base.py`
  `evict_to_free_tokens`; the `write_fence_stream` assignment in `scheduler.py`.
- Upstream: search sglang issues/PRs for eviction batching, write-back fence and staged write-back (GLM-5.2 ones:
  #28534 / #35043 staged write-back gating, #42553 GTT host pool, #37152 ROCm HiCache JIT; see `hicache`); the E1
  upstream PR was proposed, not opened.
- Metrics/trace: `sglang:eviction_duration_seconds` count/sum per step and the scheduler-thread blocking calls.
  Under ~0.1 evictions per step or no `writing_check` sync on the scheduler thread: E1 is unnecessary. About one
  eviction per step with a fence-dominated sync: the E1 run is decisive.

## Mechanism (evidenced)

Code read (SGLang v0.5.22 as mirrored by the teammate, line numbers from that build):

1. With HiCache on, `scheduler.py` (lines ~614-618) sets `cache_controller.write_fence_stream = forward_stream`.
2. A write_back eviction (`unified_radix_cache.py` `_evict_components`) calls
   `_execute_and_commit_kv_backup(write_back=True)` -> `writing_check(write_back=True)` for each victim node.
   `start_writing(wait_for_forward=True)` makes the D2H stream wait for all work already queued on the forward
   stream (`cache_controller.py` ~843-847, comment "An evicted SWA page can belong to an unfinished checkpoint").
   The CPU then waits on each ack with `finish_event.synchronize()`.
3. The eviction frees only the shortfall (`allocator/base.py` `evict_to_free_tokens`; load-back path `needed`).
   With the pool full, almost every step evicts (41 `evict_for_alloc` calls in 30 PP0 steps) and pays one wait
   for the running forward each time.

Trace evidence (llr37-v3 C104, torch profiler, 30 steps per PP stage):

- PP0 scheduler thread, 13,330 ms span: blocking runtime calls over 0.2 ms total 4,714 ms (35 %).
  `hipEventSynchronize` in `writing_check` reached from `evict_for_alloc` took 3,700.8 ms over 42 calls;
  `writing_check` from other call sites took 946.6 ms over 378 calls. 79 % of the sync time was waiting for the
  current forward (3.1 of 3.9 s). The D2H backup itself takes about 4 ms per eviction once the forward ends.
- Loop phases on PP0 (nested, so the numbers overlap): `get_new_batch_prefill` 45.3 % (`evict_for_alloc` 40.9 %,
  `writing_check` 39.1 %, `init_load_back` 22.3 %, `prepare_for_extend` 21.1 %), forward launch 13.8 %, PP
  `recv_tensor_dict` 13.9 %, `check_hicache_events` 6.8 %, `_pp_commit_comm_work` 6.2 %. PP1-PP3 show the same
  `evict_for_alloc` sync (3,642 / 4,312 / 2,841 ms).
- GPU side: about 245-252 ms of work per step with no stall inside the step. Idle between steps: median 155-212
  ms, mean 210-230 ms. GPU busy 54 % (PP0), 52 % (PP1).

Eviction anatomy (E1 PP0 trace, 12 `evict_for_alloc` calls, 6,300 ms total, about 525 ms each):
`_evict_components` submits a D2H copy and synchronizes once **per leaf node**, for about 116 nodes per
eviction, one after another. The first wait for the forward (the fence) takes about 70 ms, the 116 serial syncs
about 240 ms, and per-node CPU work about 150 ms.

Why E1 helps (experiment-backed): the evicted volume per step is unchanged (57K -> 58K tokens), while the number
of calls drops about 10x. So the fixed cost per call (the forward wait plus the per-call overhead) is paid about
10x less often. Inference, not measured: D2H volume stays at about 24 ms/step (backup 513M tokens, about 25 GB/s,
12.4 KB per token).

## Sub-items

### Scheduler-thread diagnosis (write fence)
See Mechanism. Method lesson: in PD prefill with a host cache tier, CPU-side synchronization can cost as much as
compute. Instrument the scheduler thread first: list blocking runtime calls by call site and named loop phases.

### Eviction anatomy
A slow operation splits into fence wait (~13 %), serial per-node syncs (~46 %) and CPU per node (~29 %). Do this
split before choosing a fix. It is why E2 (fence only) was dropped and batched backup was proposed instead.

### E1 patch
`items/code/evict-headroom.patch` and its note. One module-level env read, a 4-line guard (2 of them comments) and
`import os`. If `0 < params.num_tokens <
headroom`, replace `num_tokens` with the headroom. Extra victims are backed up and demoted to host, not dropped
(the `dropped` counter stayed 0).

### E1 run family (with host-tier size)
See the Result table. Host size and headroom act on different things (host hits vs beat). They partly stack.

### E1 correctness gate
See Watch out. Gate config: the pool capped at 300K tokens per PP rank, headroom 64K. Pass rule (teammate's
`gate_pass.py`): smoke 6/6, probe garbled 0 with correct >= 0.955, each long-context pass garbled 0 with needle
>= 62/64 and GSM8K >= 60/64, at least 2 passes. A failed gate automatically triggers the same-cap control without
the patch.

### E2 no write fence
`items/code/no-write-fence.patch`: when `SGLANG_HICACHE_NO_WRITE_FENCE=1`, `start_writing` skips
`device_to_host_stream.wait_stream(write_fence_stream)`; the read fence (load-back waits for forward) is kept. Sites
and a gate were prepared and a night queue listed the run, but no result exists. Status open, later dropped by the
teammate.

## Sources

- Teammate notes: prefill-opt (2026-10-27/28) README, sections "10-27 night experiment table", "new trace
  (llr37 + v3, C104)", "10-28 morning update", "10-28 08:25 update", "experiment E2".
- Teammate run analyses: run-llr37-v3-c104, -evict512k-c104, -evict512k-r2-c104, -hc500-c104,
  -hc500-evict512k-c104, -hc300-evict512k-c104 (summarize_points, analyze_pd_logs, pp_stage_times, prefill_beats,
  counters).
- Teammate traces: trace-llr37-v3-c104 (sched-pp0..3, pp-critical), trace-llr37-v3-evict512k-c104 (sched-pp0,
  timeline-pp0), trace-llr37-v3-evict512k-4r-c104 (pp-critical).
- Teammate config: evict-headroom.patch, no-write-fence.patch, site envs (v3, evict512k, evict-gate, cap300k-gate,
  nofence, nofence-gate, hc300/hc500 variants), plan-night3-1027, gate_pass.py, analyze_run.sh.
- Metric help texts: prefill `/metrics` dump of an earlier 1P1D C80 HiCache pack-up (2026-09-22).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/evict-headroom.patch` (unreleased historical overlay, diff or raw log).
- `items/code/no-write-fence.patch` (unreleased historical overlay, diff or raw log).
