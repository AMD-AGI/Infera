# 300K-ISL fraction sweep at C=64 with the in-process decode bench (GLM-5.2, TP8 / EP1 / DP-attention)

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `sweep-isl-300k-fraction-c64` from the original `kernel_profiling` task package (draft, historical).

## Purpose

Question: in a decode batch of fixed size C=64, what does raising the share of very long requests
(ISL 300,000) against a 70,000-token background do to the decode-loop TPOT? This is the "mixed
long-context batch" question every long-context model meets when its serving mix contains a tail of
very long prompts: is a long request a per-request cost (scales with how many there are), or does the
batch pay for its longest member regardless?

Tool: the in-process whole-step decode bench (handoff:tool-inprocess-step-bench; it drives SGLang's
`TpModelWorker` + `EAGLEWorkerV2` directly, no HTTP server, no Scheduler) with its heterogeneous-ISL
option `--input-len-spec` (handoff:sweep-heterogeneous-isl-batch). It measures the decode loop under
simulated acceptance: real weights, real MoE routing, a synthetic physically initialised FP8 KV prefix,
one acceptance scalar per iteration broadcast to the batch. Not a serving benchmark, not a correctness
statement.

Transferability: [arch:DSA/MLA, long-context] for the numbers; [agnostic] for the sweep design
(shuffled order, deterministic validity gate, arg read-back, per-point tenancy capture, an internal
control for the structural confound).

Takeaway for a new model: on GLM-5.2 the decode TPOT rose monotonically with the 300K share,
+6.61 % from 0 % to 100 % (11.9839 -> 12.7757 ms), and the five points that share an identical KV
reservation were still monotone (+5.36 %): TPOT kept rising with the NUMBER of 300K requests after
the first one had already set the reservation, i.e. the observation is not only a "batch contains a
long request" step. Only the ORDERING is established (shuffled run order, 1/720 by chance);
per-point magnitudes are single-shot and a byte-identical earlier control differed by 4.75 %, so do
not quote a slope. Which kernel carries the cost was not profiled, so no mechanism is claimed. These
are GLM-5.2 numbers on one host; a new model must re-measure, only the design transfers.

## How to run

The full driver is `items/command` (placeholders). Its loop, point specs, `COMMON`, tenancy capture and
ARG CHECK are the script that produced the data; the pytest/GPU-free pre-checks, gate print,
kernel-identity grep, tenancy audit and final table were run by hand from the packup's REPRODUCE steps
and are folded into the same file.

Harness interface you must satisfy (code read of `scripts/run_decode.sh` at bench commit 4676ec90):
`[CONTAINER=.. IMAGE=.. MODEL=.. WS=..] bash scripts/run_decode.sh [--dry-run] ITERATION <bench args>`.
It reads the model path from `MODEL` (it has a hard-coded default, so always pass it), asserts
`docker inspect .Image == $IMAGE` and the container label `owner == $USER`, accepts only container
names with the owner's prefix (regex in the script; adapt it for your user), refuses an existing
`$WS/iterations/<ITERATION>`, and writes `config_<suffix>.json` / `result_<suffix>.json` with a suffix
hard-coded in `bench/profile_decode.py` (set `RES_SUFFIX` in the driver to match). `--dry-run` prints
the resolved command without touching the GPU - use it once before the series.

### Design (what to keep when you redo this on a new model)

| element | GLM-5.2 choice | why |
|---|---|---|
| fixed batch | C=64 global, `--enable-dp-attention` at TP8 -> dp=8, local batch 8 | every share lands on whole requests per rank (1/8 = 12.5 % steps) |
| factor | share of ISL-300000 requests among ISL-70000 ones: 0, 12.5, 25, 50, 75, 100 % | one variable; OSL, C, flags, node, container fixed |
| spec | 0 % `--input-len 70000`; 100 % `--input-len 300000`; mixes `--input-len-spec list:<8 values>` | the spec describes ONE attention-DP rank; every rank gets the same multiset in the same order |
| run order | 50, 0, 100, 25, 75, 12.5 (shuffled, fixed in the driver) | within-run drift of 0.35-0.61 % had been measured before; ascending order would make drift collinear with the factor |
| gap | 60 s sleep between points | |
| per-point gates | `complete == True`; `realized_accept_length == 3.6134393063583814` bit-exact; `verify_iterations == 2768` | deterministic invariants of the work done; a miss means a different run, not a slow one |
| arg read-back | after each point, read `config_<suffix>.json` (`benchmark` + `server_cli`) and print `ARG CHECK: ok` | a multi-line `COMMON` over ssh once silently dropped four flags (see Watch out) |
| tenancy | `rocm-smi --showpids` before AND after each point, into a log dir (not the iteration dir) | shared host; containers ignore the batch scheduler |
| kernel identity | grep each `runtime.log` for `Set DSA backends`, `declined`, `Loading tilelang` | the requested backend is not the executed one |
| internal control | compare only the points sharing an identical KV reservation, in addition to 0-vs-100 | the 0 % point reserves less KV (uniform-max allocation) |

### Point specs (local batch 8)

| share | spec |
|---|---|
| 0 % | `--input-len 70000` |
| 12.5 % | `--input-len-spec list:300000,70000,70000,70000,70000,70000,70000,70000` |
| 25 % | `--input-len-spec list:300000,300000,70000,70000,70000,70000,70000,70000` |
| 50 % | `--input-len-spec list:300000,300000,300000,300000,70000,70000,70000,70000` |
| 75 % | `--input-len-spec list:300000,300000,300000,300000,300000,300000,70000,70000` |
| 100 % | `--input-len 300000` |

Common arguments (ONE line; reflowing it reintroduced the flag bug):

```
--tp-size 8 --ep-size 1 --enable-dp-attention --batch-size 64 --max-running-requests 64 --output-len 10000 --accept-length 3.61 --warmup-steps 10 --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope --mem-fraction-static 0.85
```

The bench resolves the rest of the server CLI itself (from the T7 harness atom):
`--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-num-draft-tokens 6
--speculative-eagle-topk 1 --kv-cache-dtype fp8_e4m3 --dsa-decode-backend flydsl --dsa-prefill-backend
flydsl --dsa-topk-backend aiter --cuda-graph-bs-decode <local bs> --moe-a2a-backend none
--disable-radix-cache --skip-tokenizer-init --disable-overlap-schedule`.

`--max-running-requests 64` is mandatory, not tuning: with speculative decoding the default resets to
48 and the per-rank `ReqToTokenPool` becomes `48 // dp` = 6 slots at dp=8; `alloc_req_slots` then fails
with a message about KV bytes that is really about slot count (code read of the pinned SGLang's
`kv_cache_configurator.py`, which sizes the pool as `max_running_requests // attn_dp_size`; the log
prints `Max running requests is reset to 48 for speculative decoding`).

### Procedure (ordered)

1. Confirm the bench has `--input-len-spec` (bench commit bce29162 or later): `python3 -m pytest tests -q`
   in the bench dir -> 60 passed, 40 subtests passed (no GPU needed).
2. Confirm the GPUs are free: `rocm-smi --showpids` -> `No KFD PIDs currently running`.
3. (Recommended, done in the follow-up 500K series, not here) one discarded warm-up run at the
   worst-case config (100 %) on a fresh container to pay the cold AITER JIT cache and fail fast on
   capacity.
4. Run the driver (`items/command`). Each point writes an iteration dir via `run_decode.sh`, which
   refuses an existing dir and records command, git head, code diff, hashes and a bench snapshot.
5. Per point: ARG CHECK, acceptance gate, kernel-identity grep, tenancy capture clean.
6. Build the table from `result_<suffix>.json` field `effective_token_latency_ms_per_user` (= TPOT,
   `elapsed*1000*C/useful_tokens`; tok/s = C*1000/TPOT is the same measurement in other units) and
   test `monotone` in share order.

### Measurement to read and decision rule

- Read: TPOT per point, delta vs the 0 % point, monotonicity across the shuffled run order, and the
  same over the equal-reservation subset (12.5-100 %).
- Ordering claim: accept if monotone under shuffled order (6 points: 1/720 by chance; 5 points: 1/120).
- Magnitude claim: only after a noise floor at fixed config on the same host (3-4 repeats of one point
  in one contiguous window). Not done here, so GLM-5.2 has an ordering, not a slope.
- If the effect is real and worth chasing: profile (graph on) the 0 % and 100 % points to attribute
  the delta to kernels; a profiled run is not a performance measurement.

### Cheap analysis before a GPU run

- Read how the bench allocates KV for a mixed batch (uniform-max: rows sized for `max(ISL)`, then the
  prefix truncated per request) so you know which points share a reservation and can build the
  internal control into the design.
- Read the attention backend dispatch for your model (on GLM-5.2 the log line
  `[dense-decode] DSA dual-graph enabled ... dispatch on max_kv_len vs index_topk=2048`): if both ISLs
  fall on the same side of every length threshold, the sweep measures a smooth length cost; if a
  threshold falls between them, expect a step and put a point on each side.
- Check which kernel actually runs at your attention-head layout (GLM-5.2: FlyDSL sparse MLA declines
  64 local Q heads under DP attention; the fallback, TileLang, is inferred from the dispatch code and was proven
  only by a with_stack trace at TP8/DPA C256, handoff:profile-ep8-c256-decode) - a 1-point smoke run plus a log
  grep for the decline, then a with_stack trace if the executed kernel matters.
- Capacity: compute KV tokens for C x max(ISL) per rank against the pool before choosing C.

## Result

GLM-5.2-MXFP4, TP8 / EP1 / DP-attention (dp=8, local batch 8), C=64, OSL 10000, simulated acceptance
3.61, 8x MI355X on <node-A>, one container, one contiguous window, 2026-09-15/16. Evidence class:
experiment, single run per point.

| 300K share | run order | TPOT ms | vs 0 % | step ms | accept gate | iters | peak GB | KV reserved tokens |
|---|---|---|---|---|---|---|---|---|
| 0 % | 2nd | 11.9839 | reference | - | exact | 2768 | 236.0 | 640512 |
| 12.5 % | 6th | 12.1261 | +1.19 % | +0.1423 | exact | 2768 | 236.0 | 2480128 |
| 25 % | 4th | 12.1853 | +1.68 % | +0.0592 | exact | 2768 | 236.0 | 2480128 |
| 50 % | 1st | 12.3450 | +3.01 % | +0.1597 | exact | 2768 | 236.0 | 2480128 |
| 75 % | 5th | 12.5503 | +4.73 % | +0.2053 | exact | 2768 | 236.0 | 2480128 |
| 100 % | 3rd | 12.7757 | +6.61 % | +0.2254 | exact | 2768 | 236.0 | 2480128 |

- All six `complete = True`; ARG CHECK ok on all six; 12/12 tenancy captures `No KFD PIDs currently running`.
- Kernel identity on every point: `Set DSA backends ... prefill=flydsl, decode=flydsl` once;
  `FlyDSL sparse MLA decode declined: q shape (48, 64, 576), need (seq, 8 or 16, 576)` x8 and
  `(8, 64, 576)` x7. Which fallback ran was not logged: TileLang is inferred from the dispatch code (proven at
  TP8/DPA C256 by with_stack, handoff:profile-ep8-c256-decode). `Loading tilelang libs` (x8, one per rank) is
  printed by every rank in every run and is not a marker.
- Progress sample (TP0 log lines): context 70004 at iteration 1 -> 79758 at iteration 2700 (0 %) and
  300004 -> 309758 (100 %), `target_graph=True` (of 2768 verify iterations in total).
- Internal control: the five equal-reservation points (12.5-100 %) are monotone 12.1261 -> 12.7757 ms
  (+5.36 %) under shuffled order (6th, 4th, 1st, 5th, 3rd; 1/120 by chance). The packup quotes
  +5.44 %; that is an arithmetic slip (12.7757 / 12.1261 = 1.0536).
- Peak allocated 236.0 GB at every point (the packup reads this as the footprint being set by
  `--mem-fraction-static 0.85`, not by the workload; not separately tested).

Status: ordering established; magnitudes open (single-shot).

Related runs and superseded claims:

| run | TPOT ms | status | note |
|---|---|---|---|
| all-70K control at byte-identical config (earlier the same day) | 12.5537 | open outlier | 4.75 % above the 0 % point = 72 % of the whole 0->100 effect; ran ~11 min after a 6-min C=256 / ISL-70000 run; tenancy not captured; cause unknown |
| one-300K arm (earlier) | 12.0989 | superseded | earlier claim "a 300K request makes the batch 3.62 % faster" compared it to the 12.5537 outlier: wrong |
| flag-bug 50 % | 12.3742 | void (4 flags lost) | vs 12.3450 with flags: 0.24 % apart |
| flag-bug 0 % | 12.0310 | void (4 flags lost) | vs 11.9839 with flags: 0.39 % apart; earlier claim "4.3 % gap 12.5537 vs 12.0310 shows contention": wrong |
| "control contaminated by a teammate's load" | - | unsupported | the other container started 15 s after that control finished |

Noise band: no repeats in this series. Elsewhere with the same harness: ~0.2 % within node, up to ~1.0 %
node to node; this host also produced the unexplained 4.75 % gap (handoff:sweep-isl-500k-fraction-c48
has one repeat at +0.124 % on another node).

## Environment

- Hardware: 1 node, 8x AMD MI355X (gfx950), shared host (other users' containers can hold GPUs while the
  batch scheduler shows the node allocated to you).
- Image: `${IMAGE}` = SGLang team branch `dev_glm52_0907`-based ROCm image + team PR #51 + #50 (record the
  image digest in your run).
- Bench: the in-process decode bench (`sglang_decode_internal_bench_and_profiling`, bench commit bce29162
  adds `--input-len-spec`; packup commit 4676ec90). See `items/env/environment.md`.
- Model: GLM-5.2-MXFP4 at `${MODEL_DIR}`; KV cache fp8_e4m3; EAGLE 5/6/1; simulated acceptance 3.61.
- Time: ~30 min machine time for six points plus ~2 min model load per point.

## Watch out

- **Ordering, not slope.** Steps per 12.5 % of share are +0.142, +0.059, +0.080, +0.080, +0.103, +0.103,
  +0.113, +0.113 ms; the 12.5->25 step is less than half the 0->12.5 step. Single runs; do not fit a slope.
- **The 4.75 % outlier.** A byte-identical earlier control gave 12.5537 ms vs 11.9839. Until the
  fixed-config spread on the host is measured, no single pair of rows is defensible on its own.
- **Flag bug.** A `COMMON` string written over three lines and interpolated into a double-quoted
  `ssh "..."` reached the remote shell with newlines, which are command separators there: `--warmup-steps 10`,
  `--mem-fraction-static 0.85`, `--enable-aiter-allreduce-fusion`, `--enable-fused-qk-norm-rope` were
  lost. Three runs still passed every gate (complete, exact acceptance, 2768 iterations). Keep `COMMON`
  on one line and read the config back after every point.
- **Uniform-max KV allocation.** One 300K request makes the batch reserve as if all were 300K (640512 ->
  2480128 tokens). The 0 % point is structurally different; use the equal-reservation subset as control.
  For capacity planning a mixed batch costs the same KV as all-longest in this bench.
- **Requested != executed backend.** FlyDSL sparse MLA declines 64 local Q heads under DP attention;
  assert the decline from logs per point; the fallback (TileLang, by the dispatch code; with_stack proof only at
  TP8/DPA C256) is not logged, and `Loading tilelang libs` is not a marker.
- **Simulated acceptance.** The gate proves the same logical work ran (acceptance is one scalar per
  iteration, OSL shared, so ISL does not enter the accounting); it says nothing about output correctness.
- **Tenancy.** Capture `rocm-smi --showpids` (not `--showtemp/--showpower/--showuse`) before and after;
  write captures to a log dir, because `run_decode.sh` refuses a pre-existing iteration dir.
- **Process control.** `pkill -f <pattern>` matched the driver's own shell (fired three times);
  killing the outer driver leaves the in-container run alive - check `docker top <container> -o
  pid,etime,args` and `rocm-smi --showpids` after any interruption; kill by PID. Do not `tail` the
  multi-MB single-line tqdm `runtime.log`; grep it.

## Open directions

- **Not profiled.** Where the +6.61 % goes is unknown. Profile (graph on) the 0 % and 100 % points with
  the in-process bench (handoff:profile-ep8-c256-decode shows the setup) and diff per-kernel time; the
  prime suspects are the attention path (sparse MLA via TileLang, the DSA indexer whose cost scales with
  context) but that is a guess. The dual-graph dispatch threshold (`index_topk=2048`) is below both ISLs,
  so it is probably not the mechanism - unverified.
- **Noise floor not measured.** 3-4 repeats of the 0 % point in one contiguous window with tenancy
  captures, before any magnitude is quoted; ABBA interleaving for 2-arm comparisons.
- **Flip conditions on a new model.** A kernel whose cost scales with `max(ISL)` in the batch (padding to
  the longest row, uniform-max workspaces) would make the cost a step at 12.5 % rather than a ramp; a
  length threshold (dense/sparse dispatch, split-KV heuristics) between the two ISLs would create a step;
  a different head layout (attention TP instead of DP) changes which kernel runs (FlyDSL vs TileLang
  here); a different C changes the share granularity and the KV headroom.
- **Not tried:** other background ISLs, other long ISLs (500K at C=48 is the sibling:
  handoff:sweep-isl-500k-fraction-c48, not comparable), other C, attention-TP layouts, real acceptance,
  the live serving stack (where the scheduler, chunked prefill and KV transfer add their own long-ISL costs).
- **Structural alternative if the long-request cost matters in serving:** route long requests to a
  separate decode pool or cap them per batch (admission policy, pdx:decode-admission-policy), or use
  context parallelism for the decode leg (pdx:decode-dpa-vs-dcp) - weigh against the measured per-request
  cost first.
- **Cheap analysis first:** read the sparse-attention decode and indexer kernels' work partitioning by
  context length (LSP/serena on the attention backend module), search upstream sglang issues/PRs for
  "long context decode" / "DSA indexer" / "sparse MLA" performance, and read the 0 % vs 100 % `runtime.log`
  for any backend message that differs; identical logs plus a monotone ramp point at a per-token cost in
  an already-identified kernel.

## Related

- handoff:tool-inprocess-step-bench - the bench used here.
- handoff:sweep-heterogeneous-isl-batch - the `--input-len-spec` feature and its F1-F4 findings (uniform-max allocation).
- handoff:sweep-isl-500k-fraction-c48 - the 500K sibling series at C=48 (different node; not comparable).
- handoff:profile-ep8-c256-decode - how to profile the same bench (next step for attribution).
- handoff:kernel-profiling-overview - where this sweep sits in the profiling method.
- handoff:decode-bench-tools-overview - which bench answers which question.
- pdx:measurement-discipline - shuffled order, noise floor, single-variable rules.
- pdx:sim-acceptance-waiver - why simulated acceptance is not correctness.
- pdx:shell-harness-traps - remote-shell quoting and pkill self-match traps.
- pdx:decode-kv-capacity - KV capacity reasoning for long ISL.

## Sources

- Pack-up "300k fraction c64" (2026-09-16): README (answer table, controls, superseded claims), results
  series analysis, notes (flag bug, shuffled order, tenancy, uniform-max confound, 4.75 % outlier,
  process traps, acceptance gate), REPRODUCE (point specs, checks), evidence key log lines, driver script.
- Research group T7 atoms: T7-sweeps-300k-fraction-c64, -shuffled-order, -validity-gate,
  -arg-check-multiline-common, -tenancy-gate, -flydsl-64head-fallback, -unexplained-outlier,
  -long-isl-cost-unprofiled, -internal-decode-harness, -noise-floor, -ops-traps.
