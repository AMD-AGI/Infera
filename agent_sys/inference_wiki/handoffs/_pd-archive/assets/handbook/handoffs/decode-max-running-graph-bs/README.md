# Decode max-running and CUDA-graph capture set

## Purpose
This node covers two coupled decode-server knobs of an SGLang PD decode leg: the running-request cap
`--max-running-requests` and the CUDA/HIP-graph capture set (`--cuda-graph-max-bs-decode`, and the explicit list
`--cuda-graph-bs-decode <ints>`). They decide how many requests a decode rank may run at once, which batch sizes run
as a captured graph (fast) and which fall back to eager, how much padding each step carries, and how much device memory
the graphs take away from runtime headroom. Transferability: **[agnostic]** for SGLang decode legs (any model), with
DSA/MTP-specific details marked below.

Takeaway for a new model:
1. Under DP attention **every global cap is divided by the DP size**: `--max-running-requests 64` with DP4 is 16
   requests per rank, and the per-rank graph capture list is clipped to that number whatever
   `--cuda-graph-max-bs-decode` says. A cap that binds does not error; requests just queue, and the throughput curve
   looks like a plausible saturation. Read the per-rank `max_running_requests` and the `Capture ... bs=[...]` log line.
2. Size the per-rank cap to the busiest rank's peak at the target concurrency (not the mean). On GLM-5.2 same-node P4D4,
   16/rank bound briefly at C44 and a rank reached 18 at C48, so 64 -> 96 (24/rank) was needed.
3. Keep max-running within the captured graph range (max-running = graph max). With one DP group (e.g. DCP decode)
   all running requests sit in **one** batch, so the graph max must be >= the expected total running.
4. Keep the capture list **dense where the per-rank batch actually lives**. A coarse 11-size list cost -8.9 % (decode
   step p50 50.5 -> 60.1 ms from padding) and freed only ~0.9 GB.
5. Graph bs does not change KV capacity (the pool is sized before capture), but graph memory is taken from the headroom
   that the mem fraction leaves; raising the cap (64 -> 80/rank) aborted with HSA out-of-resources on a tight stack
   and was neutral when it ran, because the cap never bound.

## Tree position
- Parent handoff: `decode` (Decode leg).
- Child handoffs: none.
- Sub-items covered inline (atoms of this node, see `## Sub-items`): max-running as a global cap clamping graph capture;
  decode max-running 64 -> 96 at C44/C48; per-rank count caps (req_to_token rows, metadata buffers, extra slots);
  graph bs 1..16 + host-side DSA graph variant (neutral); DP1 / DCP decode graph sizing; max-running = graph max;
  explicit sparse capture list (DCP: +1.8 %, neutral; DPA: -8.9 %, rejected); per-rank graph cap 80 (OOR at K5,
  neutral at K3); graph memory vs mem-fraction headroom (teammate data); derived extra-slot default.
- Cross-links (edges from tree.final.json): `related -> hsa-oor-headroom` (written inline in handoff `memory`).
  Related nodes (not edges): `decode-mem-fraction`, `decode-kv-capacity`, `decode-dp-balance` (inline in `decode`),
  `decode-dpa-vs-dcp`, `dcp-memory-overheads` (inline in `decode-dpa-vs-dcp`).

## How to run
Knobs (decode server; prefill and router unchanged):

| knob | meaning | rule |
|---|---|---|
| `--max-running-requests N` | GLOBAL running cap; per DP rank = N / attn_dp_size. Also sizes req_to_token rows, metadata buffers and the default `disaggregation_decode_extra_slots`. | per-rank value >= busiest rank's peak running at target C (with margin). |
| `--cuda-graph-max-bs-decode M` | top of the default capture ladder, per rank, then clipped to N / attn_dp_size | set M = per-rank cap (M x dp = N), so no batch runs eager above the captured sizes. |
| `--cuda-graph-bs-decode b1 b2 ...` | explicit capture list (v0.5.21/v0.5.22-based trees); end it at M | dense (step 1-2) over the per-rank running range; sparse only above p99. |
| harness `DECODE_MAX_RUNNING`, `DECODE_GRAPH_MAX_BS`, `DCPX_GRAPH_BS` | our harness wrappers for the three flags | our harness checks that `DCPX_GRAPH_BS` ends at `DECODE_GRAPH_MAX_BS`. |
| `--disaggregation-decode-extra-slots` | prealloc/transfer slots beyond running; default derived from the per-worker cap | read the effective value from server_args when you change N. |

Default ladder (code read): v0.5.22-based overlay 1-8 step 1, 10-32 step 2, 40-64 step 4, 72-128 step 8
(`cuda_graph_hook.py:516-523`); the v0.5.21-based tree read showed range(1,9) + range(10,33,2) (`base_cuda_graph_runner.py:76-93`).
Either is then clipped to the per-rank cap. With N 256 / DP4 the rank captured 27 sizes 1..64 (llr7 log).

Procedure (guidance, not a checklist; the steps below are a minimum bar, adapt them to the engine you have):
0. Analysis before any GPU run (cheap; see `## Open directions` for the code paths and logs). From an existing run's
   decode log, read the per-rank `max_running_requests`, the captured `bs=[...]` list and the per-rank running
   distribution. If running p90 is far below the per-rank cap and no step ran eager, raising the cap or the graph max
   is very unlikely to move throughput (llr31 was -0.3 %) and the run can be skipped; spend it on the stage that binds.
1. Baseline at target concurrency. From the decode log/metrics, get per DP rank: running mean / p50 / p90 / max,
   `#queue-req` (decode-side queue for running slots), token usage, and the captured list
   (`Capture target verify CUDA graph ... bs=[...]`, plus `max_running_requests=` in the startup line).
2. Check whether the cap binds: fraction of samples with running == per-rank cap, together with `#queue-req > 0`.
   If yes, raise N (one variable) so per-rank cap >= busiest-rank peak; keep M = N / dp.
3. Check graph coverage: share of decode steps that ran eager (no graph). Under DSA on our tree eager steps also build
   a full-width page table; coverage should be ~100 %.
4. If memory is the binding constraint, thin the capture list only **above** the observed per-rank p99; keep step 1-2
   where the batch lives. Read `avail mem` after the LAST graph capture (target verify, draft decode, draft extend);
   that is the guard metric for HSA out-of-resources (see `hsa-oor-headroom`).
5. Decision rule: keep a raised cap if the cap was observed to bind and score/qps rise beyond noise (our band: about
   +/-1-2 % single runs, closed-loop ISL drift 1-4 %); keep a thinner list only if decode step p50 at equal load is
   unchanged and the freed memory becomes KV that is used. Be wary of anything that drops free-after-capture below a
   few GB: that is a crash risk mid-run (llr25), not a trivia check.
These rules are a starting point from one model; polishing the capture list beyond "dense where the batch lives,
covers the peak" gave no measurable gain on GLM-5.2 (e2j 1..16 and dcpx11 13 sizes were both neutral).

`items/command` holds the flags (part A), the diagnostic greps (part B) and code pointers (part C).

## Result
All runs use simulated MTP acceptance (`SGLANG_SIMULATE_ACC_LEN`): throughput only, no correctness claim. Score =
AgentX total tok/s per GPU (chip) over all prefill + decode GPUs, 3600 s window.

| run (label) | change vs reference | shape / C | value | reference | delta | date | status | evidence |
|---|---|---|---|---|---|---|---|---|
| P8D8 probe | observed: `--max-running-requests 128` + graph max 128 under DP8 -> capture stops at 16 | P8D8 DPA, C80-256 sweep plan | captured `bs=[1..8,10,12,14,16]` | - | - | 2026-09-18 | fixed (raised to 256 for the sweep) | code-read + log |
| q1 A2 (warm) | decode max-running 64 -> 96 (24/rank) **+ prefill mem 0.88** (bundle) | same-node P4D4 DPA4, C44 | 21,862 | X1 21,773 (other node) | +0.4 % | 2026-10-12 | kept (enabler) | experiment, bundle, node differs |
| q1 A1 (fresh) | same | C44 | 21,433 (TTFT mean 5.91 s) | fresh C44 runs 20,347-20,729 | +3.4..+5.3 % | 2026-10-12 | info (fresh, unscored) | experiment |
| q1 A3 | same stack | C48 | 22,306 | - | - | 2026-10-12 | kept; DP3 running max 18 (> old cap 16) | experiment |
| e2j R2 (warm) | decode capture list 1..16 (every size) + host-side DSA graph variant | same-node P4D4 DPA4, C40 | 21,681 | other warm-protocol runs 22,114 / 21,921 / 21,696 (mean of all 4 incl. e2j = 21,853) | inside the -0.8..+1.2 % spread | 2026-10-12 | neutral | experiment, 1 run |
| dcpx11 | graph max 128 -> 96 + explicit 13-size list (35 -> 13 sizes) | cross-node, DCP4 decode (one DP group), C56 | 25,197 (TPOT 18.4 ms) | dcpx10 24,753 (TPOT 17.7 ms) | +1.8 % (inside ~3 % spread) | 2026-10-22/23 | neutral (kept in the DCP stack) | experiment, 1 run |
| ppdc1 | decode max-running 96 = graph max 96 (13-size list), one of 7 changes applied together in round 1 | cross-node PP4 prefill + DCP4 decode, C56 | - (bundle) | - | not isolated | 2026-10-23 | kept (bundle), second-hand rationale | inference / second-hand |
| llr9c | `--cuda-graph-max-bs-decode 96 --cuda-graph-bs-decode 1 2 4 8 12 16 24 32 40 48 64 80 96` (clipped to 11 sizes 1..64) | 4+4 cross-node PP4 prefill -> DPA4 decode, C80 | 37,990 (TPOT 19.1 ms, step p50 60.1 ms) | llr7 41,679 (TPOT 15.4 ms, step p50 50.5 ms) | **-8.9 %** | 2026-10-24 | rejected | experiment, 1 run |
| llr25 | per-rank graph cap 64 -> 80 (`--max-running-requests 320 --cuda-graph-max-bs-decode 80`), K5, decode mem 0.93 | 4+4, C96 | crash (HSA_STATUS_ERROR_OUT_OF_RESOURCES 28 min into profiling) | llr24 44,432 | - | 2026-10-26 | void | experiment |
| llr31 | same cap 80 on the K3 stack | 4+4, C96 | 46,406 | llr27 46,565 | -0.3 % | 2026-10-26/27 | neutral (cap never binds) | experiment, 1 run |

Run labels: P8D8 probe = early 8+8 GPU sweep; q1 / X1 / e2j = same-node v0.5.21 campaign rounds (A1 fresh = first run
after start, A2 warm = scored run); dcpx10/11 = cross-node DCP4-decode rounds; ppdc1 = first PP4-prefill + DCP4 round;
llr7 = 4+4 stack (teammate kit + decode kernels + custom AR), llr24 = K5 C96 stack, llr27 = llr24 + MTP K3 (the base
of the 48.2k best stack llr37).

Supporting measurements:

| observation | value | source class |
|---|---|---|
| X1 C44 (old cap 64 = 16/rank; the run q1 was compared against): DP3 running >= 16 | 5/719 metrics-TSV samples (0.70 %), 8/2,282 decode batch lines (0.35 %), other DPs 0; decode `#queue-req` 1-5 in those lines, transferred requests waited ~20 s for a slot | experiment (verify pass) |
| q1 A3 C48 running max per DP (5 s metrics) | 10 / 14 / 10 / 18 | experiment |
| later 96-cap runs (tb56) peak running per DP | 21 (unverified: atom only, source line not found) | experiment |
| llr9c per-rank running mean / p50 / p90 (C80) | ~12 / 11-12 / 18-19; step p50 60.1 ms all ranks | experiment |
| llr9c free after capture (TP0) | 10.46 -> 11.35 GB (+0.9 GB) | experiment |
| llr25 capture (K5, cap 80) | verify graphs 29 sizes, 11.62 GB; avail after draft extend 5.85 GB (vs 7.66 GB at cap 64, mem 0.93) | experiment |
| llr31 (K3, cap 80) | 9.5 GB free after capture; per-rank running mean 12 / p90 18 at C96 | experiment |
| dcpx11 free after init | 24.12 -> 28.47 GB (+4.35 GB) at decode mem 0.85 | experiment |
| graph max 64 -> 16 at mem 0.85 (decode-solo) | KV capacity 2,226,368 tokens both (0 change, measured twice) | experiment |
| e2j capture 1..16 cost | target verify capture 107.7 s, 4.13 GB; avail 10.82 vs 10.89 GB | experiment |
| teammate 3P1D TP8 decode: all graphs | ~6.4 GiB/GPU (main 4.8 + MTP 1.6); max bs 32 -> 16 saves ~3 GiB (~2 % KV) but at C176 a rank exceeded 16 in 11.9 % of time; 32 -> 24 saves ~1.5 GiB, 0.3 % of time exceeded | experiment, second-hand |
| teammate kit decode graph memory at 256/256 vs ours at 96 / 64 | 13.14 vs 6.56 GB per rank | experiment, second-hand |

Noise band: single runs; llr14 vs replicate -1.6 % and llr35 vs replicate 0.2 % on the 4+4 stack; same-node warm band
-0.8..+1.2 %; DCP rounds ~3 %. The -8.9 % of llr9c is well outside the band; +0.4 %, +1.8 % and -0.3 % are not.

## Environment
- Hardware: <prefill-node> / <decode-node>, 8x MI355X (gfx950, 288 GB HBM) each; KV over Mooncake (RDMA cross-node,
  HIP/XGMI same-node). Shapes: same-node P4D4 (TP4/DP4 attention-DP both legs), cross-node 4+4 (PP4xTP1 prefill ->
  TP4/DP4 DPA decode), cross-node DCP4 decode (TP4, EP4, DP1, `--dcp-size 4`), early P8D8 (TP8/DP8 DPA).
- Software: ${IMAGE} (SGLang v0.5.21-based ROCm image + local patches; sglang 0.5.21.dev20261008+g11b1fb21de) for the
  same-node rounds; SGLang v0.5.22-based images + local overlay (sglang commit 93034eba91 overlay for DCP) for the
  cross-node rounds; sglang 0.5.19.dev20260917+ga9fb1c3238 for the P8D8 probe. Decode EAGLE MTP K5 (5/1/6, sim 3.61)
  or K3 (3/1/4, sim 2.99). Details: `items/env/environment.md`.

## Watch out
- **The CLI value is not the effective value.** Graph capture is clipped to max_running / dp; a requested 80/96 entry
  is silently dropped. Always read the capture log line and the per-rank `max_running_requests`.
- **A binding cap looks like saturation.** No error, no OOM: the decode queues (`#queue-req` > 0) and the curve
  flattens. Check per-rank running == cap before reading a sweep's top points.
- **Size to the busiest rank, not the mean.** DP ranks are imbalanced (busiest/mean 1.4-1.6 at C40); the cap of 16
  bound on one rank only.
- **Padding is proportional to step time.** Coarse capture lists pad every step of the common batch sizes (6 verify
  rows per request under MTP K5); memory freed is small (~0.9 GB). Thin only above the observed p99.
- **DP1 decode (DCP) is different.** One batch holds all running requests; a DPA "96 / 64" recipe is not 1:1. Above the
  graph max the step runs eager, and under DSA (our tree) eager builds a full context_len-wide page table (memory
  spike). Keep max-running <= graph max.
- **Graph bs is not a KV lever.** KV is sized before capture (0 change measured). It only moves runtime headroom; read
  `avail mem` after the last capture. A larger cap at a tight mem fraction aborted mid-run with HSA out-of-resources
  (llr25), not at startup.
- **One knob moves several settings.** `--max-running-requests` also sets req_to_token rows, metadata buffers (2x
  rows) and the default extra slots (48 at 24/worker vs 0 at 64/worker; effect unmeasured).
- **Bundles and nodes.** The 64 -> 96 change was bundled with prefill mem 0.88 and ran on a different node than its
  reference; max-running = graph max in ppdc1 was one of 7 changes applied together and its rationale (eager full-width
  DSA buffers) is the teammate's. Treat both as enablers, not measured gains.
- **Simulated acceptance is not correctness.** Every score here ran with simulated acceptance.

## Open directions
GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this node:
- 64 -> 96 max-running alone (it ran bundled with prefill mem 0.88, on another node); max-running = graph max in the
  DCP stack (one of 7 changes in ppdc1); the derived `disaggregation_decode_extra_slots` (48 vs 0, status open);
  llr9 (graph max 64 on llr7) was stopped before AgentX and llr9b was voided by a guard false trigger.
- Graph-capture memory per captured size was not measured on our stacks; the freed-memory -> KV path was tried only
  on DCP (dcpx12, mem 0.87, KV not binding at C56). Eager-fallback cost on DPA was never measured (coverage ~100 %).
Where the conclusion could flip (inference): a model or hardware with a smaller decode KV cell or more free HBM, where
the per-rank running batch actually reaches the cap (on GLM-5.2 the 4+4 batch was KV-limited, p90 18 vs cap 64); a
larger per-rank batch (DP1/DCP, larger C) where a sparse list pads proportionally less (dcpx11 neutral vs llr9c -8.9 %);
fewer verify rows per request (no MTP or K3) shrinking both padding and graph memory (K3 verify 7.5 vs 10.5 GB).
If this lever stalls (cap not binding, list already dense), it is not the binding stage: re-diagnose with
`bottleneck-localization`, then consider decode KV / memory (`decode-kv-capacity`, `decode-mem-fraction`,
`hsa-oor-headroom` in `memory`), the decode layout (`decode-dpa-vs-dcp`), the P:D shape (`shape-pd-ratio-instances`)
or decode prefix reuse (`context-resend-decode-radix`).
Cheap analysis before a GPU run on a new model:
- Code (LSP/serena): `pool_configurator` (pool = max_running // attn_dp_size), `base_cuda_graph_runner` capture filter,
  `cuda_graph_hook` default ladder, `decode_cuda_graph_runner` (pad to captured size, eager path), `dsa_backend` eager
  page table, `pd_disaggregation_hook` extra-slot default, `disaggregation/decode.py` `pop_preallocated`.
- Upstream: no GLM-5.2 issue/PR was cited for this lever; the precedent is the R5 upstream PD-decode-memory research
  (v0521-cap-c44c48 pack-up). Search `gh search issues/prs` in sglang for cuda-graph-bs, max-running-requests with DP
  attention, decode extra slots, before assuming the clipping/derivation rules above still hold.
- Logs/metrics: `max_running_requests=` startup line, `Capture ... bs=[...]`, per-rank running p50/p90/max and
  `#queue-req`, eager-step count (graph coverage), `avail mem` after the last capture, decode step p50.
- Decisive vs unnecessary: running == cap with queue > 0 on the busiest rank makes a raise worth one run; p90 well below
  the cap and ~100 % coverage makes it unnecessary; a step-p50 change at equal load decides a capture-list change.

## Mechanism (evidenced)
Code read (v0.5.19/v0.5.21/v0.5.22-based trees; file:line as in the respective images):
- Request pool per rank = `max_running_requests // attn_dp_size` (`model_executor/pool_configurator.py:847`, siblings at
  `:966`, `mem_cache/kv_cache_configurator.py`, `arg_groups/moe_hook.py:571`); the capture list is filtered to
  `bs <= req_to_token_pool.size` (`model_executor/runner/base_cuda_graph_runner.py:64`).
- Default spec ladder 1-8, 10-32 step 2, 40-64 step 4, 72-128 step 8 (`cuda_graph_hook.py:516-523` in the v0.5.22-based
  overlay); the explicit list `--cuda-graph-bs-decode` (`arg_groups/fields/exec_.py:606`) is locked into the same list
  for the target-verify, draft-decode and draft-extend runners.
- Decode graphs are keyed by request batch size; a batch above the max captured size runs eager, and the `dsa_dp_sync`
  recipe then builds a full `context_len`-wide page table when `seq_lens_cpu` is absent (`decode_cuda_graph_runner.py:707-745`,
  `dsa_backend.py:~1104-1115`).
- DP ranks step in lockstep and pad to the busiest rank's batch, snapped to a captured size (`decode_cuda_graph_runner.py:1410-1412`).
- `disaggregation_decode_extra_slots` defaults to 2 x per-worker cap when per-worker <= 32, else 0
  (`pd_disaggregation_hook.py:133-149`).
- Decode admission (`pop_preallocated`) stops when req_to_token rows or metadata buffers run out
  (`disaggregation/decode.py:186-199,1364,1390`).
Experiment: llr9c step p50 +19 % (50.5 -> 60.1 ms) with per-rank running p50 11-12, i.e. batches of 9-23 padded to 12,
16 or 24 (the padding mechanism is the measured step change plus the captured list; no per-step padded-size log).

## Sub-items
### Max-running is a global cap that also clamps graph capture (pitfall, code-read + log)
P8D8 probe (2026-09-18): launched with `--cuda-graph-max-bs-decode 128` and `--max-running-requests 128` under DP8;
all 8 ranks logged `Capture target verify CUDA graph begin ... bs=[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]`. 16 = 128/8.
Per-rank ceiling: P8D8 16, P4D4 32, both 128 in flight total. Above it the server just queues; the planned top sweep
points (C144-256 on P8D8) would have measured the cap, not the shape. Fixed by raising prefill/decode max-running and
graph max to 256. Caveat: the later P8D8 saturation at C80-112 was not this cap.

### Decode max-running 64 -> 96 for C44+ (knob, experiment)
Same-node P4D4 DPA4, v0.5.21: max-running 64 = 16/rank, ladder captured `[1..8,10,12,14,16]` although graph max was 64.
In the C44 reference run X1 (cap 16/rank) DP3 hit 16 (0.70 % of metrics samples, 0.35 % of batch lines) with decode
queue 1-5 and ~20 s waits; an earlier analysis had claimed "< 0.1 %" and was refuted by the verify pass. q1 set 96 (24/rank, adds buckets 18, 20, 22, 24, extra slots auto-raised to 48),
bundled with prefill mem 0.88. Warm C44 21,862 vs 21,773 (other node), C48 22,306 with DP3 running 18. At C44 warm the
cap was not the limiter (score ~21.3-21.9k regardless). Status kept as an enabler for C48.

### Per-rank count caps (detail, code read)
With max-running 64 / DP4, per rank: req_to_token rows = 16 + 32 extra (+1 pad), metadata buffers = rows x 2 = 32,
running <= 16. `pop_preallocated` breaks when rows or metadata buffers run out, so requests in transfer are <= 32 per
rank. Count caps can bind before token capacity; list them per rank when you change max-running.

### Dense 1..16 capture + host-side DSA graph variant (neutral)
Padding probe (v0.5.21, C40): step 8 -> 9 +4.9 ms vs 7 -> 8 +1.1 ms (pad to 10). e2j captured every size 1..16 and
mounted a local patch that picks the SPARSE DSA graph variant from a host lower bound (removes a `seq_lens.max().item()`
sync that was 12-23 % of main-thread samples). Both verified active (0/1146 eager lines). Warm 21,681 vs the other
warm runs 22,114 / 21,921 / 21,696: no measurable gain; inference (from the null result, not a trace): the removed sync
was not on the GPU critical path. Capture cost: the 4 extra buckets were estimated beforehand at ~+40 s and <= +1.4 GB
(inference); measured: target-verify capture 107.7 s / 4.13 GB, avail after capture 10.82 vs 10.89 GB. Lesson: check GPU idle
before investing in host-side fixes; filling gaps in a 1-16 ladder is cheap but not a lever when padding is <= 1 slot.

### DP1 (DCP) decode: graph max >= expected total running (knob, code read)
A DCP4 decode is TP4 without attention-DP: one batch holds all running requests (max running seen at C40: 47). A DPA4
setting `--max-running-requests 96 --cuda-graph-max-bs-decode 64` is per rank there and not 1:1: at C56 >= 56 must be
captured. With 23-32 running the default ladder pads <= 1 request; 33-39 pads to 40.

### Max-running = graph max (knob, second-hand rationale)
In the PP4 + DCP4 round (ppdc1) decode max-running was set to 96 = graph max 96 so no batch runs eager above the
captured sizes (teammate's rationale: eager full-width DSA allocations). Not isolated: round 1 applied 7 changes at once
and only write_back was separated.

### Explicit sparse capture list: DCP neutral, DPA rejected
- DCP4 (dcpx11, C56): graph max 128 -> 96 and list 1,2,4,8,12,16,24,32,40,48,64,80,96 (13 sizes vs 35): free after
  init +4.35 GB, score +1.8 % (inside spread), TPOT 17.7 -> 18.4 ms. The freed memory did not convert: decode mem
  0.85 -> 0.87 on top (dcpx12, KV 9,263,616 tokens, +4.4 %) scored 24,651 (KV not binding at C56).
- DPA4 (llr9c, C80): the same list clipped to 11 sizes 1..64 cost -8.9 % (step p50 +19 %), freed ~0.9 GB. The DPA
  per-rank batch lives at 6-24 where the sparse list has steps of 4-8.
Lesson: the same list can be harmless where the batch is large (DCP: 23-32 running in one batch in an early DCP run, max 47 seen at C40) and costly where it is
small (DPA, ~12 per rank).

### Per-rank graph cap 64 -> 80 (pitfall + neutral)
llr25 (K5, mem 0.93): 29 verify sizes 11.62 GB, 5.85 GB free after all captures; crashed with
`HSA_STATUS_ERROR_OUT_OF_RESOURCES ... Available Free mem : 0 MB` 28 min into profiling. llr31 (K3, where verify-graph
memory dropped 10.5 -> 7.5 GB): ran, 9.5 GB free, 46,406 (-0.3 %): per-rank running mean 12 / p90 18 at C96, so the
old cap of 64 never bound; the batch was KV-limited. Lesson: check the per-rank running distribution before raising a cap.

### Graph memory vs mem-fraction headroom (teammate, second-hand)
3P1D TP8 decode: all decode graphs ~6.4 GiB/GPU (main 4.8 + MTP 1.6). Max bs 32 -> 16 saves ~3 GiB (~2 % KV) but a rank
exceeded 16 in 11.9 % of C176 time (eager fallback); 32 -> 24 saves ~1.5 GiB with 0.3 % excess. Non-KV usage at full
load ~12.6 GiB/GPU: mem 0.92 leaves ~9 GiB, 0.95 ~1 GiB (OOM risk). The graph saving was an order of magnitude smaller
than the mem 0.85 -> 0.92 step (~19 GiB/GPU, KV +12.4 %), and for clean attribution the teammate changed only mem.

Separate teammate runs (SGLang 0.5.19, P8D8 and P8D4, second-hand): with `DECODE_GRAPH_MAX_BS=256` and DP8 the per-rank
captured list reached 32; at C144 running per rank never reached 32 and graph coverage was 100 % (no eager steps). At
P8D4, graph max bs 64 instead of 256 freed graph memory (7.7 GB/rank at 256) for KV.

### Derived extra slots (open)
Our 24/worker cap gives `disaggregation_decode_extra_slots` 48; the teammate's 64/worker (256/DP4) gives 0. Effect
unmeasured; the running cap itself rarely bound (busiest rank >= 24 in 3 of 726 samples).

## Sources
- Pack-up p8d8 agentx-sweep (2026-09-20): analysis max_running_cap, notes section 5.
- Pack-up v0521-cap-c44c48 (2026-10-13): spec PLAN v2, working_process Q1 A1/A2/A3, research R1 (decode admission),
  R3 verify (refuted R-2, R-5), R5 verify, decode.kvcache.report sections 2.2 and 3.
- Pack-up v0521-1p1d-agentx-c44 (2026-10-12): working_process R042, R050, R054, R057.
- Pack-up dcp4-pd (2026-10-22): spec perf_knobs K4/K8, HANDOFF_r5b section 4.
- Pack-up dcpx-pack-fix-best (2026-10-23): opt.readme sections 4-5.
- Pack-up ppdc-pp4-dcp4 (2026-10-23): opt.readme row 7, ppdc1 site env, harness config dcpx (`DCPX_GRAPH_BS`).
- Pack-up ppda-pp4-dpa4-kf (2026-10-23): gap-vs-teammate analysis E5.
- Pack-up llrepro-atomdyn-tune (2026-10-25): README results, notes 2-3, llr9c bneck, llr9c site env, PLAN.priority A1.
- Pack-up llrepro-k3-mtp (2026-10-26): README, llr25 decode key lines. Pack-up llrepro-k3-fp8-gemm-mem (2026-10-27):
  README, notes. Optimization ledger rows 9, 25, 27, 31.
- Teammate 3P1D v0.5.21 RESULT section 4.8; teammate P8D4 / C144 analyses (2026-09-22, 2026-10-08).
