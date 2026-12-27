# 300K-ISL fraction sweep at C=64 with the in-process decode bench (GLM-5.2, TP8 / EP1 / DP-attention)

Completed diagnostic/reproduction procedure and selected observed outputs.

Question: in a decode batch of fixed size C=64, what does raising the share of very long requests (ISL 300,000) against a 70,000-token background do to the decode-loop TPOT? This is the "mixed long-context batch" question every long-context model meets when its serving mix contains a tail of very long prompts: is a long request a per-request cost (scales with how many there are), or does the batch pay for its longest member regardless?

Tool: the in-process whole-step decode bench (handoff:tool-inprocess-step-bench; it drives SGLang's `TpModelWorker` + `EAGLEWorkerV2` directly, no HTTP server, no Scheduler) with its heterogeneous-ISL option `--input-len-spec` (handoff:sweep-heterogeneous-isl-batch). It measures the decode loop under simulated acceptance: real weights, real MoE routing, a synthetic physically initialised FP8 KV prefix, one acceptance scalar per iteration broadcast to the batch. Not a serving benchmark, not a correctness statement.

Transferability: [arch:DSA/MLA, long-context] for the numbers; [agnostic] for the sweep design (shuffled order, deterministic validity gate, arg read-back, per-point tenancy capture, an internal control for the structural confound).

Takeaway for a new model: on GLM-5.2 the decode TPOT rose monotonically with the 300K share, +6.61 % from 0 % to 100 % (11.9839 -> 12.7757 ms), and the five points that share an identical KV reservation were still monotone (+5.36 %): TPOT kept rising with the NUMBER of 300K requests after the first one had already set the reservation, i.e. the observation is not only a "batch contains a long request" step. Only the ORDERING is established (shuffled run order, 1/720 by chance); per-point magnitudes are single-shot and a byte-identical earlier control differed by 4.75 %, so do not quote a slope. Which kernel carries the cost was not profiled, so no mechanism is claimed. These are GLM-5.2 numbers on one host; a new model must re-measure, only the design transfers.

## Source and conditions

Original recorded handoff: `sweep-isl-300k-fraction-c64`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| s2_pct0 | 11.9839 | 11.9839 |
| s6_pct12 | 12.1261 | 11.9839 |
| s4_pct25 | 12.1853 | 11.9839 |
| s1_pct50 | 12.345 | 11.9839 |
| s5_pct75 | 12.5503 | 11.9839 |
| s3_pct100 | 12.7757 | 11.9839 |

## Procedure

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

## Watch out

1. Pass common arguments as a single shell line across SSH. Read the saved benchmark and server CLI back for every point before plotting.
2. Budget the entire batch for the 300K maximum. Repeat the same control across the sweep and report the observed ordering without assuming a linear slope.
