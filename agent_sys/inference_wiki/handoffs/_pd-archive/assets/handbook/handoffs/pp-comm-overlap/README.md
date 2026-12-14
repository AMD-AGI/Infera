# SGLANG_PP_COMM_OVERLAP=1 (PP tensor comm on a dedicated stream)

## Purpose

`SGLANG_PP_COMM_OVERLAP=1` is an SGLang environment switch for pipeline-parallel (PP) serving. With it, the
inter-stage tensor send / recv / commit of the PP event loop run on a dedicated communication stream instead of the
scheduler's `schedule_stream`; per a code read, without it the forward stream waits on the whole `schedule_stream`
(including queued PP comm), and its effect on per-step gaps was not traced. It applies to a
**PP prefill** in a PD-disaggregated deployment (here: PP4 x TP1 prefill feeding a separate decode), where the
lockstep PP ring makes every per-step stall visible as prefill throughput and TTFT.

Transferability: **[agnostic SGLang PP]** (any model served with an SGLang PP prefill under PD; the correctness
hazard below applies to any PP prefill whose KV is shipped by an out-of-stream transfer engine such as Mooncake).

Takeaway for a new model: the flag is a real prefill lever (GLM-5.2: +1.7 % at C80 when adopted, and removing it
later cost -14.4 % at C104 on the final stack), **but on its own it corrupted output under real acceptance**:
with PP chunked prefill, a non-final chunk's KV can be RDMA-read by the transfer worker before the stage forward
that writes it has finished. A teammate's 2-hunk patch ("v3", in `items/code/`) gates that read on a
`forward_stream` event and restored correctness (second-hand); its throughput cost is unmeasured (one 48,360 run on another node pair vs our 48,408 without v3).
Use the flag only together with that gate (or an equivalent upstream fix), and verify with prompts longer than the
prefill chunk size under real acceptance. A sibling switch, `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1`, crashed
(assertion) with a prefill that carries an MTP/EAGLE draft and was dropped.

## Tree position

- Parent handoff: `prefill-pp4-tp1` (PP4 x TP1 prefill instead of TP4/DP4-attention prefill).
- Ancestors: `prefill` (Prefill leg) -> `root`.
- Child handoffs: none.
- Sub-items covered inline (no tree node of their own): the PP chunk-KV race and the v3 chunk-wait patch
  (section "Mechanism (evidenced)"); `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` (section "Sub-items").
- Cross-links (edges from tree.final.json):
  - `causes -> best-stack-garble` (the 48k stack garbles under real acceptance; this flag is the main cause).
  - `related -> transfer-event-gating` (non-final chunk sends must be gated on the forward stream; same hazard).
- Incoming links: `best-stack-garble` has `caused-by -> pp-comm-overlap`; `transfer-event-gating` has
  `related -> pp-comm-overlap`. Sibling `pp-async-batch-depth` (`hazard -> best-stack-garble`) exposes the same
  race and is fixed by the same patch.

## How to run

Knobs (prefill only; nothing changes on the decode):

| knob | value | where |
|---|---|---|
| `SGLANG_PP_COMM_OVERLAP` | `1` | prefill container environment (default off; `environ.py`) |
| chunk-wait gate (patch v3) | applied | `python/sglang/srt/disaggregation/prefill.py`, see `items/code/pp-chunk-wait.patch` |
| `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM` | leave unset (0) | do not use with a prefill that runs an MTP/EAGLE draft |

Procedure (one variable vs a stated reference; see `items/command`). The steps below are guidance and a minimum
bar, not a checklist to polish; adapt them to your stack. The correctness gate (step 6) is the one part not to skip.

0. Analysis first (cheap, before GPU hours): do the code read, upstream search and trace reading listed in
   "Open directions" below. Run the experiment only if it can discriminate between named hypotheses (e.g. "prefill
   inter-step gaps are PP comm waits" vs "gaps are HiCache fences / early-send copies").
1. Start from a working PP prefill reference (here PP4 x TP1, `--chunked-prefill-size 8192`, `--pp-async-batch-depth 1`,
   eager prefill, overlap schedule forced off because pp > 1) and measure it at the operating concurrency, ideally
   3 runs (GLM-5.2 spread at C80 was +-0.8-0.9 %).
2. Apply the chunk-wait patch to the prefill image or mount it over `disaggregation/prefill.py` (the race exists
   without the flag too, but the default timing hides it; see Mechanism).
3. Add `SGLANG_PP_COMM_OVERLAP=1` to the prefill environment only. The kit used here needed a new prefill-env hook
   (`PREFILL_ENV_EXTRA`); check your launcher actually passes it into the prefill container.
4. Confirm it is live: per the code read, the prefill log should contain a line with `communication overlap enabled`
   (`PP tensor communication overlap enabled`; an earlier reference run without the flag had 0 such lines). The archived
   key-line extracts of the GLM-5.2 runs do not include this line, so it was not re-checked here. Check liveness
   explicitly: in this campaign a kernel overlay flag (llr22) was a silent no-op because its patch target module was
   absent in the image.
5. Measure what tells the story: score (tok/s/GPU) with qps and the ISL of the mix (closed-loop mixes drift several %),
   TTFT p50/p90, prefill PP0 batch rate (batches/s); useful extras are decode prealloc-wait fraction, transfer-queue
   depth, KV transfer latency and the count of 1800 s `KVPoll.WaitingForInput` timeouts.
6. Correctness gate with REAL acceptance (no `SGLANG_SIMULATE_ACC_LEN`) — this protects against silent corruption, so
   keep it: the essential part is prompts longer than the chunk size (long-context needle / long-prefix GSM8K at
   ~16k and ~26k+ tokens) at concurrency 1 and at load, plus a short-prompt probe (200 prompts at concurrency 64).
   The GLM-5.2 gate also used a cold-long-prefix smoke, a 1319-prompt probe for rare failures and 100k prompts.
7. Decision rule: keep if the score gain exceeds the noise band (or TTFT tail / prefill batch rate improve with a
   neutral score) AND the gate is at the clean-config level (0 garbled). If the gate fails, the flag is not usable
   until the transfer read is ordered after the producing forward. If the delta sits inside the noise band, do not
   grind on it: see "Open directions".

## Result

Score = AgentX total tok/s per GPU over all 8 GPUs (4 prefill + 4 decode), 3600 s, simulated acceptance (3.61 at
EAGLE K5 for the C80 series, 2.99 at K3 for the C104 series). Simulated acceptance means **these scores say nothing
about correctness**.

Adoption at C80 (2026-10-25; reference = "llr14 config", the then-best stack: PP4 x TP1 prefill + async depth 1,
DP-attention 4 decode + kernel overlay + decode custom all-reduce + decode mem 0.93 + stream-interval 30):

| run | change | score | TTFT p50 / p90 s | KV xfer p50 / p90 s | status | evidence |
|---|---|---|---|---|---|---|
| llr14 / llr14r / llr19 | reference, 3 runs | 43,043 / 42,366 / 42,659 (mean 42,689) | 3.47-3.80 / 9.04-10.06 | 1.51-1.64 / 3.65-4.13 | reference | experiment |
| llr21 | + prefill `SGLANG_PP_COMM_OVERLAP=1` | 42,983 (recomputed from jsonl; json lost to a full disk) | 3.17 / 6.81 | - | kept | experiment |
| llr21r | llr21 replicate | 43,716 | 2.99 / 6.62 | 1.24 / 2.56 | kept | experiment |
| llr22 | llr21 + a kernel flag that turned out to be a no-op (= 3rd replicate) | 43,497 | 3.09 / 7.16 | 1.23 / 2.77 | kept | experiment |
| llr21 config mean | 3 runs | **43,399 (+1.7 % vs 42,689)** | p90 6.6-7.2 vs 9.0-10.1 (no overlap of the two sets) | | kept | experiment |
| llr23 | llr21 config at C88 | 44,233 (+1.9 % vs C80 mean) | 4.09 / 11.96 | 1.75 / 4.18 | info (concurrency) | experiment |
| llr20b | llr14 + prefill `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` | AssertionError at PP3 | - | - | rejected | experiment |

Side metrics llr21 config vs llr14 config: prefill PP0 2.18 vs 2.09 batches/s; decode transfer-req per rank 2.6 vs
3.3; decode prealloc-wait fraction 0.10-0.13 vs 0.15. Run-to-run spread at C80: llr14 config +-0.8 %, llr21 config
+-0.9 % (3 runs each). The +1.7 % is about 2x the spread; the TTFT p90 shift is the cleaner signal.

Cost of removing it on the final stack at C104 (2026-10-27/28; "llr37" = the best stack, llr35 config at C104: K3
MTP + draft FP8 + tuned decode GEMMs + decode mem 0.95, overlap ON, decode custom AR ON):

| run | settings | CONC | score | delta vs 48,408 | other | status | evidence |
|---|---|---|---|---|---|---|---|
| llr37 / llr37r | overlap ON, custom AR ON | 104 | 48,713 / 48,103 (mean 48,408; with a 3rd run llr37r2 the mean of 3 is 48,204) | ref | qps 3.209 / 3.213; 3 / 4 timeouts | reference | experiment |
| llr44 | overlap OFF only | 104 | 41,457 | **-14.4 %** (-14.0 % vs the later mean of 3, 48,204; computed) | qps 3.211 -> 2.853; prefill PP0 1.93 -> 1.61 batches/s; TTFT p50 6.3 -> 9.2 s; decode running/rank 12 -> 10; prealloc-wait 0.60 -> 0.84; transfer-req 5.6 -> 7.6; ISL 115.3k; 12 timeouts | info (cost of the safe setting) | experiment |
| llr45 / llr45r | overlap OFF + decode custom AR OFF | 104 | 42,186 / 37,919 | -12.9 % / -21.7 % | 14 / 17 timeouts; unstable | info | experiment |
| llr46 | same | 96 | 42,543 | | 5 timeouts | info | experiment |
| llr48 | same | 88 | **44,245** (best garble-free-settings number, single run) | -8.6 % | TTFT p50 4.8 s; 1 timeout | info | experiment |
| llr47 | same | 112 | 39,475 | | 21 timeouts | info | experiment |
| teammate llr37 + v3 | overlap ON + async ON + custom AR ON + chunk-wait patch v3, other node pair | 104 | 48,360 | -0.1 % | 11,624 requests, 0 errors | kept (fix) | second-hand experiment |

"Timeouts" = decode log lines `Decode transfer failed ... timed out after 1800.0s in KVPoll.WaitingForInput`; they
rise with concurrency and are more frequent with overlap off (correlation only; the prefill-side cause was not
measured). The cost of the flag at C104 (-14.4 %) is far larger than its gain at C80 (+1.7 %); the reason was not
measured (inference: at C104 the stack sits closer to prefill-bound, so prefill step time matters more).

Correctness under real acceptance (teammate bisect, 2026-10-27, second-hand; base = the llr35 stack):

| configuration | smoke | short-prompt probe correct / garbled | needle / long-prefix GSM8K, 16k | ~26k | 100k |
|---|---|---|---|---|---|
| llr35 unpatched | 5/6 (cold long prefix garbled) | 0.945 / 10 (200) | 13/64 / 1/64 | - | 2/16 / 1/16 |
| llr35 minus overlap (HiCache off) | 6/6 | 0.975 / 0 (200) | 2/16 / 3/16 (async still on) | - | - |
| clean-k3 (kit default + K3) | 6/6 | 0.985 / 0 (200) | 16/16 / 15/16 | - | - |
| clean-k3 + overlap | 5/6 | 0.970 / 0 (200) | 2/16 / 1/16 | - | - |
| clean-k3 + overlap + v1 (recv-side `record_stream`) | 5/6 | 0.960 / 1 | 3/16 / 0/16 | - | - |
| clean-k3 + overlap + v2 (v1 + send-side `record_stream`) | 5/6 | 0.965 / 0 | 1/16 / 0/16 | - | - |
| clean-k3 + overlap + v3 (chunk-wait gate) | 6/6 | 0.980 / 0 (200) | 16/16 / 15/16 | 8/8 / 8/8 | - |
| full llr35 + v3 (HiCache, overlap, async, custom AR, all decode options) | 6/6 | 0.972 / 0 (1319) | 64/64 / 63/64 | - | 16/16 / 16/16 |

Status: **kept, conditionally** — it stays in the best stack only together with the chunk-wait gate. Replicates: C80
3 runs; C104 cost measured once (llr44, single run); v3 perf measured once on another node pair (no same-node v3-on/off A/B, so its cost is not isolated).

## Environment

- Hardware: 2 nodes x 8 MI355X (288 GB HBM each); the experiment used 4 GPUs per node:
  `<prefill-node>` GPU4-7 = PP4 x TP1 prefill, `<decode-node>` GPU4-7 = TP4 / DP4 DP-attention decode.
  KV over Mooncake RDMA, 8 RDMA NICs registered per node, cross-node `<prefill-node> -> <decode-node>`.
- Software: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches), Mooncake transfer engine,
  aiter kernels; model GLM-5.2 MXFP4 (`${MODEL_DIR}`), EAGLE MTP on both legs (K5 = 5/1/6 at C80, K3 = 3/1/4 at C104).
- Prefill: `--chunked-prefill-size 8192`, `--schedule-policy shortest-prefill-first`, `--pp-async-batch-depth 1`,
  eager (no CUDA graph), `--mem-fraction-static 0.88`, `SGLANG_PP_LAYER_PARTITION=20,20,20,18`, KV fp8_e4m3,
  HiCache write_back (host tier 250 GB/rank), `--disable-overlap-schedule` (also forced off for pp > 1).
- Workload: AgentX closed loop, 3600 s, C80 (adoption) and C88-C112 (cost sweep), simulated acceptance for perf.
- Full details: `items/env/environment.md`.

## Watch out

- **Silent corruption.** The flag let a non-final chunk's KV be RDMA-read before its stage forward finished. Perf runs
  with simulated acceptance (and lm-eval GSM8K, which extracts only the last number) did not show it. Requests whose
  prompt is split into chunks break: prompts longer than the chunk size, and (teammate's explanation) shorter prompts
  split at a batch boundary when several are packed into one chunk-sized batch. With the async trigger this reproduced
  per request at concurrency 1. On the clean config + overlap the short-prompt probe had 0 garbled, but on the full
  llr35 stack it had 7-10 garbled of 200, so a short-prompt probe alone is not a sufficient gate.
- **Same bug, second trigger.** `--pp-async-batch-depth 1` exposes the identical race (fixed by the same v3 patch).
  Any change that lets the scheduler CPU run further ahead of the GPU can expose missing GPU -> transfer ordering.
- **Gain depends on the operating point.** +1.7 % at C80 vs -14.4 % for removing it at C104. Re-measure the safe
  setting at the final concurrency, not at the one where the flag was adopted.
- **Overlap-off instability.** Without the flag the C104 stack was unstable (37.9-42.5k) with more 1800 s transfer
  timeouts; that correlation is not a mechanism.
- **v3 is not the end of correctness work.** Under a capped prefill pool (300k tokens/stage, to force eviction), the
  v3 stack still showed 4 garbled of 200 probe prompts in both a test and its control (teammate, second-hand), i.e. a
  separate open race; the uncapped 1319-prompt run was clean.
- **Flag liveness.** The launcher needed a prefill env hook; grep the prefill log for `communication overlap enabled`.
- **`SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1`** asserts `batch.spec_info is result.next_draft_input`
  (`disaggregation/prefill.py:896`) on the last PP stage when the prefill runs an EAGLE draft.
- **Disproved fixes.** `record_stream` on received proxy tensors (v1) or on sent tensors (v2) did not fix the garble;
  do not repeat the allocator-reuse hypothesis without new evidence.
- Single runs: the C104 cost (llr44) and the v3 run (48,360, another node pair) are one run each.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this node:
- Per-step effect never traced; why +1.7 % at C80 but -14.4 % when removed at C104 is unmeasured (inference: closer
  to prefill-bound); C104 cost and the v3 run are single runs (v3 on another node pair); the cause of the extra timeouts with overlap off too.
- The capped-pool 4/200 garble (v3 test and control alike) is an open, separate race; E4 (no cached-prefix early send,
  `SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=0`) was queued by the teammate, result not in the sources.
- `SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1` was only tried with a prefill EAGLE draft (assert); untested without.
When the conclusion could flip (inference): no PP prefill (TP/DPA prefill) makes the flag moot; a decode-bound
operating point shrinks its value (C80 gain was small); a transfer engine that reads in-stream, or an image whose
non-final chunk send is already gated for pp > 1, removes the correctness hazard; chunk size vs prompt length changes
how often the race is hit.
If this lever stalls (deltas inside noise): re-diagnose the binding stage (`bottleneck-localization`); consider
`hicache-evict-headroom` (E1, +2.6-3.0 % teammate), ring decoupling (tree node pp-lockstep-bubbles, E4),
`shape-pd-ratio-instances` (2P1D above ~C88 per teammate; P:D > 1 untested here), `decode-dpa-vs-dcp` if decode binds.
Cheap analysis before a GPU run on a new model:
- Code (LSP/serena): `managers/scheduler_pp_mixin.py` `event_loop_pp_disagg_prefill`, `pp_comm_stream_ctx`,
  `_pp_wait_forward_dependencies`; `disaggregation/prefill.py` `process_prefill_chunk`,
  `process_batch_result_disagg_prefill`, `maybe_send_cached_prefix_chunk`. Decisive: if the non-final-chunk wait
  event is already set for pp > 1, v3 is unnecessary; if not, plan the patch before any perf run.
- Upstream: `gh search prs/issues` for "PP_COMM_OVERLAP", "pp comm stream", "disaggregation chunked prefill pp
  garbled", "pp-async-batch-depth". No GLM-5.2 upstream PR exists for this lever (v3 is local); the related ordering
  example is sglang draft PR #46819 (`dcp-pack-fix`, keeps the producer wait).
- Trace/metrics: prefill per-stage busy % and inter-step idle and its split (PP recv/sync vs HiCache fence vs early-send
  copy; GLM-5.2: 155-222 ms idle vs 236-263 ms busy), PP0 batches/s, TTFT p90, decode prealloc-wait. If the idle is
  not PP comm waits, or the prefill is far from binding, a run is unlikely to pay (inference); if PP recv/sync
  dominates the idle, the A/B is worth its GPU hours.

## Mechanism (evidenced)

Perf side (code read of the SGLang v0.5.22-based image, `managers/scheduler_pp_mixin.py`):
- PREFILL with pp > 1 always runs `event_loop_pp_disagg_prefill`; overlap schedule is forced off for pp > 1.
- Without the env, `pp_comm_stream_ctx` is a `nullcontext` (`:588`), so commit / send / recv (`:694`, `:863`, `:904`)
  run on `schedule_stream`; `_pp_wait_forward_dependencies` makes the forward stream wait on the whole
  `schedule_stream` (`:711-718`). The env (`:584-599`) moves PP tensor comm to a dedicated stream. The graph fence
  path (`:697-702`) is not used by the eager prefill (code read).
- Effect on per-step gaps was not traced; the measured effect at C80 is TTFT p90 9.0-10.1 s -> 6.6-7.2 s and prefill PP0 2.09 -> 2.18 batches/s.

Correctness side (teammate code read + experiments, second-hand):
- `process_prefill_chunk` (`disaggregation/prefill.py`) sends the chunk just launched immediately when the overlap
  schedule is off (always the case under PP). The Mooncake worker reads device memory outside any CUDA stream.
- The overlap-schedule path already gates these reads on a completion event (a non-final-chunk wait event in
  `process_batch_result_disagg_prefill`, and `_early_send_wait_event` in `maybe_send_cached_prefix_chunk`), but both
  were set only when `enable_overlap` is true; PP launches on `forward_stream` and was not covered.
- The default PP loop is correct only because the CPU blocks on send/recv each step and stays close to the GPU;
  comm overlap and async depth remove that implicit sync.
- Patch v3 records an event on `forward_stream` before sending a non-final chunk under pp > 1, and extends the
  cached-prefix early-send gate to pp > 1. Evidence it is the cause: v3 alone fixes both triggers; v1 / v2 do not;
  chunk 16384 partially masks the bug (measured with the async trigger: ~14k prompts improved to 9/16 and 4/16,
  ~26k prompts still broke, 0/8 needle).

## Sub-items

### PP chunk-KV race and the chunk-wait patch (v3)
See Mechanism and `items/code/pp-chunk-wait.md`. Test signature (teammate, second-hand): chunked prompts break,
output degrades in the context part (needle wrong, newlines lost); with the async trigger it reproduced at
concurrency 1.

### SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM=1 (rejected)
Skips PP output communication for pure chunked batches (gate `scheduler_pp_mixin.py:47-56`, skip result
`:943-963`). Eligible-batch upper bound in the reference log: 14,744 of 37,904 prefill batch lines were
`#new-seq: 1, #new-token: 8192`. llr20b failed in warm-up: PP3 `AssertionError` at `disaggregation/prefill.py:896`
(`assert batch.spec_info is result.next_draft_input`). Inference (not verified): the EAGLE draft input travels with
the PP outputs, so skipping the output comm breaks it. A first attempt (llr20) failed for an unrelated reason (full
shared disk). Lesson: PP output-skipping shortcuts assume stage outputs carry only logits; test PP knobs with the
full speculative-decoding config.

## Sources

- pack-up llrepro-ppcomm-c88 (2026-10-25): README Results, notes 1-2 and 9, results summary, site files llr20b-llr23.
- pack-up llrepro-atomdyn-tune (2026-10-25): code-read report, section C (prefill PP overlap, verified).
- pack-up llrepro-c104-conc (2026-10-27): README (llr37, correctness warning).
- pack-up llrepro-garblefree-sweep (2026-10-28): README Parts 1-2, site llr44.
- optimization ledger (2026-10-28): rows A-20, A-21, A-44 to A-48, section F.
- teammate notes prefill-opt (2026-10-27/28): sections "llr35 garbles under PD long context", "new mechanism
  hypothesis", "llr37 + v3 re-run"; patch pp-chunk-wait.patch.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/pp-chunk-wait.patch` (unreleased historical overlay, diff or raw log).
