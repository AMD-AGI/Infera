# R2: pick the decode DP rank by in-flight input/KV demand

## Purpose

R2 is a router policy for PD-disaggregated serving with a data-parallel-attention (DPA) decode instance. Each new request
goes to the decode DP rank with the least *in-flight input-token demand* (tokens already booked on that rank plus this
request's tokens). Without KV information from the decode, the default (legacy) pick is a smoothed round-robin by
recent dispatch count (code-read by a teammate, sub-item D). R2 is the router switch `--decode-input-demand on`
(Infera PR #188).

- **Bottleneck it targets:** decode KV capacity imbalance across DP ranks. One rank is KV-full and builds a
  pre-allocation queue, while other ranks have room. In the stage histograms this shows up as TTFT spent in the decode
  `decode_bootstrap` stage, the wait for decode-side KV pre-allocation.
- **Transferability:** [agnostic] when the decode has more than one DP rank or more than one decode instance; a no-op on
  a single TP decode instance (one DP rank, one instance). It applies to any PD deployment whose decode has more than one DP rank, whose
  requests vary widely in context length (agentic, long-context), and whose decode does not report KV blocks or KV events
  to the router.

**Takeaway for a new model.**
1. When decode speed (TPOT/ITL) matches a reference but TTFT does not, split TTFT by stage and by decode DP rank.
2. If `decode_bootstrap` is high and uneven, and every decode rank received almost exactly the same number of requests,
   the router is balancing by request count.
3. In that case, turn on demand-based picking. On GLM-5.2 it gave +6.6 % on our PP4+DPA4 4+4 stack at C80
   (34,288 -> 36,543 tok/s/chip). The TTFT p90 fell from 22.95 to 10.04 s.
4. It pays only when decode KV binds. In the teammate's runs:
   - At P8D8 C80, where decode KV was slack, it was neutral (-1.01 %).
   - At P8D4 it gave +9.3 %, but a node change is confounded with that number.
5. R2 balances tokens, not request counts. Where the decode step time binds and KV has headroom, the teammate's
   request-weight extension is the next step (see Sub-items).
6. Guard against its failure mode: a decode rank that fails transfers releases KV at once, looks emptiest, and attracts
   more requests.

## Tree position

- **Parent handoff:** `router`, "Router and request placement".
- **Child handoffs:** none (leaf).
- **Sub-items covered inline (no separate node):**
  - the gap analysis that found the lever;
  - the ledger design rules;
  - the request-weight extension (`--decode-request-weight`);
  - "R2 off is not request-count balancing";
  - router in-flight vs decode running;
  - the failing-rank amplification pitfall.
- **Cross-links (edges in tree.final.json):**
  - `found-by -> gap-analysis-vs-reference`
  - `pays-only-if -> decode-bound-diagnosis`
  - `relieves -> decode-dp-balance`
- **Related nodes (not edges):**
  - `router-kv-aware-recipe`: what the legacy decode pick does without decode KV events.
  - `router-ab-method`: shadow mode and same-binary A/B.
  - `live-config-verification`: the env name differs per router build.

## How to run

**Knobs.** All are router-side; there are no engine changes.

| knob | values | where | note |
|---|---|---|---|
| `--decode-input-demand` | `off` / `shadow` / `on` (default `off`) | router CLI (`python3 -m infera.server ... --router-backend rust`) | Upstream (Infera PR #188, e54e9c62). The router reads it as env `INFERA_DECODE_INPUT_DEMAND`. |
| `INFERA_R2_DECODE_DEMAND` | `off` / `shadow` / `on` | router container env | Older branch env name. The router binary in a newer image did not contain this string (code-read on the binary), so the env name must match the build. |
| `--router-policy kv-aware` | required | router CLI | The branch code refuses routing experiments under any other policy (`validate_policy`, code-read). |
| `--decode-request-weight W` / `INFERA_DECODE_REQUEST_WEIGHT` | 0 = off; the teammate used 180,000, then 1,000,000 | router | Optional extension (sub-item C). It needs R2 on. |
| `INFERA_R2_DECODE_HIT_CREDIT` | 0..1 | router env (branch) | "R2 decode hit credit": per the teammate, "mechanism works, no gain". Not used. |

**Procedure (one variable vs a stated reference).** The steps are guidance, not a gate: adapt them to your stack, and
do not spend tokens polishing trivia. Keep the transfer smoke (step 6) and the engagement check (step 4); they protect
against wrong conclusions and the failure pitfall.
0. **Analyze before spending GPU hours.** Do the cheap analysis in `## Open directions` (code read of the router pick,
   the PR #188 / #213 history, the per-rank metrics of an existing run). If it shows no KV-full rank with a queue, skip
   the A/B and look at the levers listed there instead.
1. **Diagnose.** If no existing run gives the numbers, run the reference with R2 off at the target concurrency. Read:
   - `sglang:per_stage_req_latency_seconds{stage="decode_bootstrap"}` per decode `dp_rank` (mean = sum / count);
   - `num_decode_prealloc_queue_reqs` per rank;
   - per-rank KV usage over time;
   - the per-rank request counts.

   Count-based routing shows near-identical per-rank counts (ours: exactly 2,379 on each of 4 ranks) together with a
   queue on one KV-full rank while another rank has room.
2. **Shadow pre-run (optional, cheap).** Set `--decode-input-demand shadow`. The router keeps the legacy pick but logs, per
   candidate, `demand_cost`, `selected`, `legacy_selected` and `demand_suggested` (target `infera_router::routing_experiments`).
   - Check that input lengths are known; an unknown length falls back to the legacy pick.
   - Check that the suggestion differs from the legacy pick in a meaningful share of decisions.
3. **A/B.** Use the same binary and the same engines, and change only the switch. Restart the router, then flush the
   prefill caches (or restart P/D) before each round.
4. **Verify that the switch engaged.**
   - The router startup Config line shows `decode_input_demand: On` (CLI build) or `decode: On` (env build).
   - With routing-experiment logging, check the per-candidate `demand_mode=On` and count `selected=true` against
     `legacy_selected=false`.
5. **Measure.** Read the score (tok/s/chip), qps, the TTFT p50/p90, the per-rank `decode_bootstrap`, the prealloc queue,
   the per-rank request counts (they should become unequal), ITL/TPOT (they can rise slightly), and the mean ISL (mix drift).
6. **Run a transfer smoke after every engine restart.** The teammate used 96 concurrent requests of about 8k tokens and
   checked for non-empty responses and zero `Decode transfer failed`. This guards against the failing-rank pitfall.

**Decision rule.**
- **Keep** if the score rises beyond the noise band (about ±3.5 % for one AgentX run) and per-rank `decode_bootstrap`
  equalizes, with the mix (ISL) unchanged.
- **Neutral** when decode KV is slack. In that case, look at the prefill or at the step-time balance instead.
- **If ITL p90 / interactivity is the binding target and KV has headroom,** try the request weight (sub-item C).
- `items/command` shows the flags, the shadow log reads and the metric greps.

## Result

Our runs used PP4xTP1 prefill on `<prefill-node>` plus TP4/DPA4 decode on `<decode-node>`, cross-node, AgentX C80, one
A1 run each. Scores are AgentX total tok/s/chip with simulated MTP acceptance 3.61.

| label | change | reference | value | delta | conc | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| ppda3 vs ppda1 (ours; ppda1 = our PP4+DPA4 stack before R2) | router env `INFERA_R2_DECODE_DEMAND=on` only (dryrun tokdiff = router env only) | ppda1 34,288 | 36,543 | +6.6 % | C80 | 4+4 PP4 / DPA4 | 2026-10-23 | kept | experiment, single run each |
| ppda3 vs the teammate's reference kit | (the kit hard-codes `--decode-input-demand on`) | teammate 4+4 C80 37,310 | 36,543 | -2.1 % | C80 | 4+4 | 2026-10-23 | info | experiment (the reference was later reproduced on our nodes: llr1 = 37,392) |
| teammate P8D4 (second-hand) | `INFERA_R2_DECODE_DEMAND=on` | P8D4 tuned 21,081 | 23,051 | +9.3 % | C80 | 8 P GPUs + 4 D ranks | 2026-10-10 | kept | second-hand, node change confounded |
| teammate 3P1D (second-hand) | t1b-r2 = t1-r1aff (R1 + prefill session affinity) + R2 | 21,639 | 22,340 | +3.2 % | C144 | 3x TP4 prefill + TP8/DPA decode | 2026-10-13 | kept | second-hand |
| teammate P8D8 (second-hand) | R2 vs A0 baseline, first 43 min (run preempted) | output 156.37 tok/s/GPU | 154.79 | -1.01 % | C80 | P8D8, 4K chunk | 2026-09-24 | neutral | second-hand, decode node differed |

**ppda1 -> ppda3 details (ours; source: the pack-up summary.tsv and the server-metrics export).**

| metric | ppda1 (R2 off) | ppda3 (R2 on) | teammate reference |
|---|---|---|---|
| score tok/s/chip | 34,288 | 36,543 | 37,310 |
| qps | 2.372 | 2.520 | 2.553 |
| mean ISL | 114,721 | 115,055 | - |
| TTFT p50 / p90 s | 4.12 / 22.95 | 3.87 / 10.04 | 3.75 / 10.83 |
| TPOT ms | 20.0 | 20.9 | ~20.3 (ITL) |
| decode_bootstrap mean per DP rank, s | 3.69 / 7.45 / 5.20 / 3.60 | 1.09 / 1.09 / 1.38 / 1.30 | 1.19 / 0.96 / 1.65 / 1.22 |
| requests per decode rank | 2,379 x 4 | 2,405 / 2,708 / 2,451 / 2,491 | 2,708 / 2,923 / 2,152 / 2,418 |
| prefill queue p90 s | 0.97 | 1.00 | - |
| transfer_kv stage p50 / p90 s | 1.67 / 3.71 | 1.74 / 3.66 | - |

- Per-rank values come from the engine's cumulative `/metrics` histograms, so they include warm-up. The ppda3
  `decode_bootstrap` means were computed for this handoff from the pack-up's server-metrics export (sum / count). That
  is a read of measured data, not a new run.
- Router log of ppda3 (verified):
  - Of 10,056 final decode picks, 8,437 differ from the legacy pick (`legacy_selected=false`).
  - The selected picks per rank are 2406 / 2708 / 2451 / 2491.
- Causation: the ppda1 -> ppda3 delta is measured and the tokdiff was the router env only. A later audit wrote: "the
  +6.6 % for ppda3 is a measured difference; that R2 caused it is not proven". After that audit, the router log was found
  and showed R2 engaged (`demand_mode=On`, 8,437 changed picks).

**Teammate run details (second-hand).**
- **P8D4** (new nodes `<node-A>` -> `<node-B>`):
  - One-hot-one-cold samples fell from 36 % to 0.2 %.
  - The mean rank-occupancy gap fell from 42 to 14 pp.
  - The mean D allocation wait fell from 10.5 s to 3.3 s; its p90 fell from 41.4 s to 10.6 s.
  - TTFT p90 fell from 45.8 s to 16.1 s.
  - ITL p50 rose from 19.89 ms to 21.11 ms.
  - The number of KV-budget-blocked requests rose from 1,427 to 2,131, but each block was short.
  - After balancing, the bottleneck became total capacity: in 36 % of samples all 4 ranks were above 85 % at once.
- **3P1D C144:**
  - KV > 90 % time fell from 6.0 % to 1.1 %.
  - The prealloc wait per rank fell from 0.51 to 0.00.
  - TTFT p50 / p90 fell from 11.2 / 24.4 s to 10.1 / 19.2 s.
  - ITL p50 rose from 14.0 ms to 15.8 ms.
  - Per-rank running requests diverged to 7.17-8.67. KV is flattened, but batches are less even.
- **P8D8 C80 (43-min window):**
  - The KV used-token CV across 8 ranks fell from 0.444 to 0.184.
  - The busiest single-rank KV fell from 99 % to 70 %.
  - Allocation waits over 1 s fell from 21 to 0 (of about 7k requests).
  - Mean TTFT went from 9.215 to 9.054 s.
  - The main wait stayed in the prefill path (prefill queue 4.42 vs 4.24 s), so throughput did not move.
  - The teammate's verdict: R2 balances decode KV but gives no proven throughput gain there.
  - The R2 arm's warm-up had 3 responses with no content (A0 had none); the teammate could not rule out a correctness
    issue from that evidence. The 6,987 scored requests had no errors.

**The 48k stack.** R2 was ON in every run of the teammate's kit, including all llr runs (llr = runs reproducing and then
extending the teammate's 4+4 kit), and therefore in the final best stack llr37. In llr7, the best run on 10-24, the decode
picks per rank were 2612 / 2991 / 2717 / 2518. Whole-run per-rank averages of running requests spanned 9.0-9.9 (about
-6 % / +3 % of the mean); per-rank KV usage averages were within about 5 % (verified re-read of the router and engine logs).

**Noise and replicates.** Every row is one run. The run-to-run spread for one AgentX run is about ±3.5 % (teammate's
measurement, from a different workload shape); our campaign notes that the closed-loop mix itself varies by more than
3 % between runs. The +6.6 % ppda3 delta is above that band; the +3.2 % 3P1D delta is at its
edge (the teammate accepted it as ">= 3 % and the mechanism is consistent").

## Environment

- **Hardware:**
  - 8x MI355X GPU nodes.
  - Ours: cross-node 4+4. Prefill is PP4xTP1 on `<prefill-node>` GPU0-3; decode is TP4 with DP-attention 4 on
    `<decode-node>` GPU0-3.
  - KV moves over Mooncake RDMA.
  - The teammate shapes were P8D8, P8D4, 3P1D (3x TP4 prefill + TP8 decode), 1P1D and 4+8 on the same GPU type, partly
    on a second cluster `<cluster>`.
- **Software:**
  - `${IMAGE}`: SGLang v0.5.22-based ROCm image plus local patches. Ours used the sglang overlay 93034eba91. The teammate
    kit image had sglang 0.5.22.dev20261018+g8dee3f6bdb.
  - Router: the Infera Rust router (`infera-router`, launched via `python3 -m infera.server --router-backend rust`).
  - R2 upstream: Infera PR #188 (e54e9c62, 2026-10-19), with earlier env-only versions on a dev branch. Request weight:
    Infera PR #213.
  - Workload: AgentX via InferenceX 918524ff, 3600 s windows. MTP acceptance is simulated
    (`SGLANG_SIMULATE_ACC_LEN=3.61`).
- See `items/env/environment.md`.

## Mechanism (evidenced)

- **Code-read, router branch `routing_experiments.rs` / `policy.rs`** (read at Infera dev-branch commit c8b0069f, which
  already contains the request weight and the hit credit; which commit the ppda3 router binary was built from is unknown):
  - Under `on`, the decode cost per candidate rank is `booked input tokens on that rank + this request's input tokens`.
    The rank with the minimum cost wins. Ties break on the legacy load, then on candidate order.
  - The booking is an RAII reservation, taken inside the selection lock at pick time. It is released exactly once when
    the request completes or is abandoned.
  - It is never keyed by prefix, so equal prompts add.
  - If any input length is unknown, or a rank holds unknown bookings, the policy falls back to the legacy pick.
  - The source comment says: "Token demand is a router estimate, not physical allocator occupancy."
- **Code-read (teammate) of the legacy decode pick:**
  - The decode does not report `kv_block_size`, so the in-flight blocks count as 0.
  - Each dispatch counts 1.0, and all counts decay by x0.97 per dispatch. The result is a smoothed round-robin by recent
    dispatches.
  - This explains the exactly equal 2,379 x 4 per-rank counts in ppda1 (consistent with it; the per-pick log of ppda1
    was not read).
- **Experiment:** the queue sat on one KV-full rank while other ranks had room.
  - The queued rank was at >= 0.9 KV usage in 75.8 % of cases.
  - In 93.4 % of cases another rank was below 0.8 with an empty queue (ppda1).
  - With R2 on, the per-rank `decode_bootstrap` fell to the reference level (table above).
  - That count-based splitting caused the ppda1 imbalance is INFERRED from these data.

## Sub-items

### A. How the lever was found: gap analysis vs a stronger reference (2026-10-23)

The teammate's 4+4 C80 kit (37,310) was 8.8 % above our ppda1 (34,288). Ours vs the teammate:
- Completed requests: 8,605 vs 9,264.
- qps: 2.372 vs 2.553.
- TTFT mean / p90: 9.10 / 22.95 s vs 5.53 / 10.83 s.
- Time after the first token: 19.36 vs 19.31 s (equal).
- Prefill compute, KV transfer stage, per-token decode, decode KV pool (3.04M vs 3.00M tokens per rank): all equal.

So the whole gap was TTFT, and it sat in `decode_bootstrap`:
- Ours: 3.69 / 7.45 / 5.20 / 3.60 s.
- The teammate's: 1.19 / 0.96 / 1.65 / 1.22 s.

That is about 3.8 s more, matching the 3.6 s TTFT gap.

The analysis ranked R2 first among 6 one-variable candidates (E1). Its prediction was "decode_bootstrap toward ~1.2 s,
TTFT p90 down, qps up". ppda3 met all three.

Caveats on the comparison:
- The images and router binaries differed.
- The teammate's router flags were inferred from the kit, not from a log.
- The server-side histograms include warm-up.

Lesson: when decode speed matches but TTFT does not, split TTFT by stage per decode DP rank. Equal per-rank request
counts under unequal KV demand point to count-based routing.

### B. Design rules for a demand ledger (teammate plan, 2026-09-24, second-hand)

The R2 implementation plan set these rules before any GPU run:
- Decouple "input length" from prefix lookup. The old path depended on the worker's `kv_block_size`, which the decode
  lacked, so it produced empty blocks.
- Compute the length with the engine's own tokenizer/template, once, shared by P and D.
- Mark an unknown length explicitly; never treat it silently as 0.
- Keep per-attempt state: attempt id, worker/rank, demand, released flag.
- Read the load, pick and book in one short critical section, with no network I/O or tokenization under the lock.
- Book from dispatch, including the time waiting for P, not from the decode start.
- No prefix dedup.
- Release exactly once on fail, retry or cancel.
- Fixed tie-break.
- Score v1: the least `in-flight input demand + new request demand`.
- Start in shadow mode, logging both choices and the unknown share.
- Go to GPU only if the lengths match the engine and the choices differ meaningfully. An earlier configuration had a D
  alloc_wait p99 of only about 1.4 ms, which warned that the gain might be small.

The branch code read above follows these rules: RAII release, book-in-lock, unknown -> fallback, additive equal prompts.

### C. Extension: balance request counts too (`--decode-request-weight`, teammate, second-hand)

**Why R2 is not enough.** DPA ranks step in lockstep, so the busiest rank's running-request count sets the step time.
R2 balances tokens, so one rank can hold several short requests against another rank's one long request.

**The step-time fit.** The teammate's 2P1D C176 fit (v0.5.21, R² 0.93-0.94) was:

  step ms = 23 + 0.8·busiest_reqs + 4.2-4.85·busiest_ctx(M) + 0.17-0.19·total_reqs + 0.24-0.25·total_ctx(M)

- On v0.5.21, one extra request on the busiest rank costs as much as about 170-190k tokens.
- On v0.5.22 at C88 it was about 1.05M tokens (R² 0.86).

**The cost model.** `--decode-request-weight W` adds `W x held in-flight requests` (+1 at dispatch, -1 at stream end) to
the R2 cost. This is the same form as Dynamo's `decode_blocks + w x active_requests`.

| run (second-hand) | reference | value | delta | note |
|---|---|---|---|---|
| 1P1D C88, same deployment, W=0 (= R2) vs W=1,000,000 | 26,462 tok/s/GPU, interactivity p90 55.7 | 27,186, p90 79.6 | +2.7 % throughput, +43 % p90 interactivity | TTFT mean 8.29 -> 9.50 s (+15 %); busiest-rank running median/p90 8/11 -> 6/8; context imbalance busiest/mean 1.23/1.44 -> 1.52/1.84 |
| 4+8 C88, R2 (10-21) vs R2 + W=1,000,000 (10-23) | 29,071 @ p90 50.7 | 31,088 @ 71.7 | +6.9 % | Not a same-deployment A/B: different days, and the W run used a separately compiled router binary. Decode KV slack (mean use 30 %, no rank > 0.9); hit the single PP4 prefill's limit |
| 4+8 C64, R2 (old image) vs R2 + W (new image) | 27,253 @ 66.0 | 28,981 @ 86.0 | +6.3 % | Image also changed (confounded) |

**Scope.**
- Use it only with KV headroom. The teammate's own note says request-count balancing "helps little at KV-full points
  (4+4 C80, 2P1D C176)" and that it cannot replace R2, because R2 exists for KV balance.
- That remark is about request-count balancing on top of R2. It is not a statement that R2 itself does not help at
  4+4 C80; our ppda3 was +6.6 % there.
- The teammate later proposed a hybrid policy: pick the least-running rank among ranks under a KV threshold, and fall
  back to R2 when all ranks are near it. It is not measured here.
- Our best stack did not use the request weight.

### D. Pitfall: turning R2 off is not request-count balancing (code-read, teammate)

With R2 off and no decode `kv_block_size`, the legacy pick counts in-flight blocks as 0 and does a smoothed round-robin of
recent dispatches (x0.97 decay). It does not know when requests finish, and it drops the token ledger. So "R2 off" is
not a valid proxy for "balance by request count". Know what the fallback measures before using "feature off" as an
experiment arm.

### E. Detail: router in-flight is not decode running (teammate, second-hand)

At 1P1D C88 (180k weight run), the router's in-flight count per decode rank was 6-11 (66 in total), while the decode
actually ran about 30. More than half of the in-flight requests were still in prefill or transfer. Two consequences:
- A router counter booked at dispatch over-counts the decode batch.
- Calibrate the request weight from the engine's step-time regression, not from the router's counters.

The weight 180,000 (from the v0.5.21 fit) proved too small on v0.5.22, where the refit gave about 1.05M tokens per
request, so the next runs used 1,000,000.

### F. Pitfall: least-load routing amplifies a fast-failing decode rank (teammate, 2026-10-14, second-hand)

**What happened.**
- After a decode-only restart in 3P1D, decode DP4 could not receive KV from the first minute.
- There were 596 `Decode transfer failed`, 595 of them on DP4. The prefill logged `Failed to send kv chunk`.
- Failed requests release their KV at once, so DP4 looked emptiest and R2 sent it more requests.
- C144 aborted with 54/144 = 37.5 % no-content responses and a TTFT of 232 s.

**Root cause.** A second restart of the same configuration was clean: the transfer smoke passed 96/96 with 0 failures.
So the fault was that restart, not the tokenizer-worker change being tested. The root cause of the rank's transfer
failure was not found.

**Lessons.**
- A least-load router needs a health or failure-rate input, or a per-rank circuit breaker.
- Run a transfer smoke after every engine restart (see `transfer-timeouts`: a decode-only restart can leave stale
  prefill-side links).

## Watch out

- **Env name per build.** The branch router reads `INFERA_R2_DECODE_DEMAND`; upstream reads `--decode-input-demand` /
  `INFERA_DECODE_INPUT_DEMAND`. In one newer router binary the branch env name did not appear at all (the string count
  was 0). We infer that the branch name would be ignored there; this was not tested. Verify that R2 engaged from the
  router startup Config line, not from your launch script.
- **R2 needs `--router-policy kv-aware`** (branch code). It falls back to the legacy pick whenever an input length is
  unknown.
- **Evidence strength.**
  - Our gain is one run per arm (+6.6 % vs about ±3.5 % noise). The engagement was verified from the router log, but no
    replicate exists.
  - The teammate's P8D4 +9.3 % is confounded with a node change.
  - The teammate's 3P1D +3.2 % is at the noise edge.
  - All throughput numbers use simulated MTP acceptance. That is not output correctness.
- **It only pays when decode KV binds.**
  - At P8D8 C80 (slack decode KV, prefill-bound) it was -1.01 % while KV became far more even.
  - Diagnose first (`decode-bound-diagnosis`).
- **Costs.**
  - Request counts per rank diverge, and ITL can rise. This was seen in the teammate's 3P1D (ITL p50 14.0 -> 15.8 ms)
    and P8D4 (19.89 -> 21.11 ms) runs, and in our ppda3 (TPOT 20.0 -> 20.9 ms).
  - Once balanced, the limit moves to the total decode KV capacity. At P8D4, all 4 ranks were above 85 % in 36 % of
    samples. The next levers are capacity: decode mem fraction, DCP, KV dtype.
- **Failure amplification.** A rank that fails transfers looks idle and attracts load (sub-item F). Run a transfer smoke
  after every restart, and watch the per-rank `Decode transfer failed` counts.
- **Request-weight cost.** The request weight trades TTFT and context balance (+15 % TTFT mean at 1P1D C88) for ITL tails.
  Do not use it at KV-full points.
- **Mix drift.** The closed-loop AgentX mix varies by more than 3 %. Compare qps, TTFT and the stage histograms together
  with the score, and check the mean ISL.
- **Open questions.**
  - Is there short-term rank imbalance at the moments a rank is full under R2? This needs a per-timestamp cross-rank
    comparison.
  - The exact Infera commit inside each image is unknown.

## Open directions

GLM-5.2 numbers here are priors, not rules.
- **Not tried or not isolated.** The ppda1 -> ppda3 A/B was never replicated. R2 was ON in every llr run, so its share at
  C96/C104 on the 48k stack (llr37) is unmeasured. The request weight and the teammate's hybrid (least-running under a
  KV threshold, else R2) never ran on our stack. No health input or per-rank circuit breaker exists; the failing rank's
  root cause is open. Short-term rank imbalance under R2 (per-timestamp cross-rank view) was not read.
- **When the conclusion could flip (inferred from the runs above).** Decode KV slack -> neutral (P8D8 -1.01 %; the 4+8
  points had no rank > 0.9). One DP rank per decode instance (for example a DP1 DCP decode) leaves R2 nothing to choose.
  A router that receives decode KV blocks/events no longer falls back to count-based picks, so the gap R2 closed may not exist.
  A narrow ISL spread makes token and count balancing similar. A decode prefix reuse path would make the ledger (no
  prefix dedup, "router estimate, not physical allocator occupancy") over-count.
- **If this lever stalls:** the limit moves to total decode KV (`decode-kv-capacity`, `decode-mem-fraction`), the decode
  layout (`decode-dpa-vs-dcp`), the P:D ratio / instance count and untested DEP decode (`shape-pd-ratio-instances`),
  decode prefix reuse (`context-resend-decode-radix`), or step-time balance (`decode-dp-balance`).
- **Cheap analysis before a GPU run on a new model.**
  - Code (open with LSP/serena): `rust/router/src/routing_experiments.rs` (demand cost, booking, unknown-length
    fallback) and `rust/router/src/policy.rs` (`pick_targets`, the legacy decode pick, `validate_policy`). Check whether
    the decode reports `kv_block_size`; if it does, the legacy pick is not the smoothed round-robin.
  - Upstream: Infera PR #188 (R2), PR #213 (request weight); Dynamo's `decode_blocks + w x active_requests` cost.
  - Metrics from an R2-off reference run: per-`dp_rank` `decode_bootstrap`, `num_decode_prealloc_queue_reqs`, per-rank
    KV usage over time, per-rank request counts; then a shadow run's `demand_suggested` vs `legacy_selected` share.
  - Unnecessary if the prealloc queue is ~0 and `decode_bootstrap` is low and even (the teammate's earlier D alloc_wait
    p99 of ~1.4 ms was this warning), or if shadow rarely changes the pick. Decisive if, as in ppda1, a queue sits on a
    KV-full rank while another rank is < 0.8 with an empty queue and per-rank counts are equal.

## Sources

- Pack-up ppda-pp4-dpa4-kf (2026-10-23): gap-vs-reference C80 analysis; patch note `prep_ppda3` (ROUTER_EXTRA_ENV hook,
  DCPX_R2 knob).
- Pack-up llrepro-pp4-dpa4 (2026-10-24): README results table; results/ppda3 (summary.tsv, server-metrics export).
- Pack-up llrepro-atomdyn-tune (2026-10-25): analysis "audit ours vs llr7" §1 R2; "coderead R2/EC/KF" §R2 (verified).
- Tuning ledger (2026-10-23T14:1x, 16:4x; 2026-10-24T08:1x, 08:3x entries).
- Infera router source on the dev branch: `rust/router/src/routing_experiments.rs`, `rust/router/src/policy.rs`
  (pick_targets).
- Teammate reports (second-hand):
  - R2 4K validation bottleneck report (P8D8, 2026-09-24);
  - P8D4 optimization §7 (2026-10-10);
  - 3P1D RESULT §3 and operations STATUS (2026-10-13/14);
  - 1P1D decode-balance RESULT §0-2 and STATUS (2026-10-21/22);
  - 2P1D v0.5.22 README (10-22 directions table; 10-23 08:40 R2-off note; 4+8 C88/C64 balance results);
  - router implementation A/B plan §R2 (2026-09-24).
