# Shortest-prefill-first schedule policy

## Purpose
This node covers the prefill-side scheduling knob `--schedule-policy shortest-prefill-first` (SPF). It is the fix for
**head-of-line blocking inside one prefill rank**: the symptom is a long prefill queue even though the prefill GPUs are
not busy all the time. Transferability: **[agnostic]**. It applies to any PD-disaggregated SGLang prefill with prefix
caching serving an agentic mix, i.e. many small continuation prefills (a few thousand uncached tokens) plus rare huge
cold first turns (one to several hundred thousand tokens).

Takeaway for a new model: if prefill busy time is well below 100 % but the prefill queue is long, measure how much of
the busy time is a single request filling the whole chunk. If that share is large, turn on SPF on the prefill only and
make it a one-variable A/B. On a teammate's 2P1D GLM-5.2 stack SPF gave +15.4 % (30,659 -> 35,377 tok/s/GPU at C176,
second-hand, one run per arm, measured on a config whose decode warm state the teammate later root-caused and
retired as a baseline; see Result). The costs are an extreme TTFT tail, because SPF has no aging (TTFT max 685 s at C176 and
1,182 s at C192), and a smaller gain or a loss once decode KV is the binding limit. `hrrn` is the fallback policy that
has aging. SPF is part of our best stack (llr37 = the 48,204 tok/s/chip stack run), but we never isolated its
contribution on our own stack.

## Tree position
- Parent handoff: `prefill` (Prefill leg). Direct parent direction (inline in the parent, not a handoff):
  `prefill-scheduling` (Prefill scheduling: policy, chunk size, delayer).
- Child handoffs: none.
- Sub-items covered inline: none are declared in the tree. This handoff also covers these related atoms:
  the HOL diagnosis method (per-rank analysis), PrefillAdder admission order, prefill batch-efficiency metrics, and the
  deferred "reserve share for short requests" decision. See `## Sub-items`.
- Cross-links (edges from tree.final.json): none declared. Related nodes (not edges): `prefill-chunk-size`,
  `prefill-pp4-tp1`, `hicache-write-policy`, `prefill-complete-policy`, `saturation-signatures`, `score-anatomy`.

## How to run
Knobs (prefill server only; decode and router are unchanged):

| knob | value | note |
|---|---|---|
| `--schedule-policy` | `shortest-prefill-first` | prefill leg only. The default is `fcfs`. |
| `--schedule-policy` | `hrrn` | fallback if starvation shows up (aging with "processed tokens since arrival / uncached"). |
| prefix caching | required | SPF raises `ValueError("Experimental shortest-prefill-first requires prefix caching")` when the radix cache is disabled (code read). |
| `--chunked-prefill-size` / `--max-prefill-tokens` | unchanged, as in the reference | SPF reserves part of this per-round budget for shorter waiting requests. Keeping the chunk fixed in the SPF round keeps the A/B readable. |

Procedure (guidance, one variable vs a stated reference; adapt or skip steps that do not apply - the steps are a
minimum bar to save GPU hours, not a checklist to polish):
0. Analyse before spending GPU hours (see `## Open directions`, last bullet): confirm the policy exists in your build
   (`items/command` part C), read the scheduler path, and compute the HOL counters of step 2 from logs you already have.
   If those counters show no head-of-line blocking, the SPF A/B is unlikely to discriminate anything (inference);
   spend the run on the binding stage instead.
1. Baseline at the target concurrency with `fcfs` (an existing run's logs and metrics scrape are fine).
2. Diagnose before switching. Use `items/command` part B to compute, per prefill rank: busy %, queue mean and p90, the
   share of busy time where **one request fills the whole chunk**, runs of >= 5 consecutive single-request chunks, and the
   fraction of seconds in which one rank idles while another has >= 5 queued. SPF is a candidate when busy is clearly
   below 100 % while the queue is long, and the single-request-chunk share is large (teammate: 49 %).
3. Restart **only the prefill** with `--schedule-policy shortest-prefill-first` (decode stays warm, so the decode
   restart confound is avoided; give the prefill the decode's speculative flags so the decode is warm from the first
   round, and still check decode step time at equal load between the two arms). Run the same bench length at the same concurrency.
4. Read: tok/s/chip, qps, mean ISL, prefill queue (mean, p90), single-request chunk share, idle-while-queued fraction,
   decode running/rank, decode requests waiting for transfer/rank, and the TTFT distribution up to p99.9 and max.
5. Decision rule: keep if tok/s/chip rises beyond the noise band and no request fails or times out from starvation.
   Watch TTFT max against the client timeout (the teammate's client used TCP_USER_TIMEOUT 900 s). If the TTFT tail
   approaches the timeout as concurrency rises, try `hrrn` (or add aging to SPF) before raising concurrency further.
6. When concurrency is raised later, re-check decode KV (fraction of time KV > 90 %, decode KV allocation wait). SPF
   moves the binding limit to decode KV (see Result, C192).

`items/command` holds the flags (part A), the diagnostic greps/metric reads (part B) and the code-read pointers (part C).

## Result
All numbers use simulated MTP acceptance (throughput rounds produce garbled output by design). They are throughput
only and say nothing about correctness.

Teammate 2P1D (2 prefill instances TP4 with DP-attention, 1 decode TP8; 16 GPUs; SGLang v0.5.21-based; HiCache
write_back; per-GPU over 16 GPUs; 3600 s window). Run labels are the teammate's (a1-wb = write_back FCFS reference,
a1-spf = same + SPF, a4/a5 = later re-runs on other nodes):

| run | change vs reference | C | tok/s/GPU | reference | delta | date | status | evidence |
|---|---|---|---|---|---|---|---|---|
| a1-wb | write_back, `fcfs` (reference) | 176 | 30,659 | - | - | 2026-10-20 | reference | experiment, second-hand |
| **a1-spf** | + prefill SPF (prefill-only restart) | 176 | **35,377** | a1-wb 30,659 | **+15.4 %** | 2026-10-20 | kept | experiment, second-hand, 1 run |
| a1-spf C192 | same stack, C176 -> C192 | 192 | 33,698 | a1-spf C176 35,377 | -4.7 % | 2026-10-20 | rejected (concurrency) | experiment, second-hand |
| a1-pcwb | SPF + write_back + prefill_complete, full restart (cold decode) | 192 | 32,339 | a1-spf C192 33,698 | -4.0 % | 2026-10-20 | not kept (confounded by cold decode) | experiment, second-hand |
| a4-spf | SPF, new nodes, 1st round after decode restart (cold decode) | 176 | 33,793 | a1-spf 35,377 | -4.5 % (95.5 %) | 2026-10-21 | replicate (cold) | experiment, second-hand |
| a4-spf2 | same as a4-spf, 2nd round (decode warm) | 176 | 34,862 | a1-spf 35,377 | -1.5 % (98.5 %) | 2026-10-21 | replicate | experiment, second-hand |
| a5-pmtp | SPF + prefill also runs the EAGLE flags (new baseline) | 176 | 34,582 | a4-spf (cold) 33,793 | +2.3 % | 2026-10-21 | kept (fix of the cold/warm gap) | experiment, second-hand |

Inside the a1-wb -> a1-spf pair (teammate, 60 min each):

| metric | a1-wb (fcfs) | a1-spf | change |
|---|---|---|---|
| completed requests / mean input / output tok/s/GPU | 14,192 / 124.4k / 237.9 | 15,657 / 130.2k / 265.3 | +10.3 % / +4.7 % / +11.5 % |
| P50 / P90 interactivity | 50.8 / 45.4 | 50.0 / 46.0 | flat |
| prefill queue / arrival -> complete | 10.9 / 19.4 s | 3.25 / 12.1 s | queue -70 % |
| busy time where one request fills the 8192 chunk | 49 % | 23 % | |
| seconds with a rank idle while another queues >= 5 | 38 % | 9 % | |
| decode per rank: running / KV / KV>90 % / waiting for transfer | 8.35 / 0.79 / 41.8 % / 8.28 | 9.79 / 0.74 / 27.5 % / 5.21 | running +17 % |
| TTFT p50 / p90 / p95 / p99 / p99.9 / max (s) | 9.8 / 40.3 / 60.0 / 138.7 / 237 / 280 | 7.3 / 15.0 / 25.5 / 86.4 / 283 / 685 | 0.1 % tail worse |
| requests with TTFT > 120 s | 187 | 106 | |

At C192 with SPF: decode KV > 90 % rose 27.5 % -> 61.9 %, decode KV allocation wait 0.21 -> 2.46 s, bootstrap
0.19 -> 2.34 s, running/rank fell 9.79 -> 9.50, TTFT p99.9 645 s and max 1,182 s, still 0 errors.

On our cross-node stack (4+4 GPUs, PP4xTP1 prefill):

| run | what | C | tok/s/chip | reference | delta | date | status | evidence |
|---|---|---|---|---|---|---|---|---|
| ppdc1 | bundle (7 items): PP4 prefill + SPF + HiCache write_back + no weight offloader + prefill mem 0.88 + decode empty_cache + decode max-running 96, on a DCP4-decode stack | 56 | 27,426 | dcpx11 (TP4/DPA prefill + DCP4 decode, fcfs) 25,197 | +8.8 % (bundle) | 2026-10-23 | kept (bundle) | experiment; SPF share not separated |
| llr37 | best stack, includes SPF on the PP4 prefill | 104 | 48,204 (mean of 3) | - | - | 2026-10-27/28 | kept | SPF never ablated on this stack |

Noise and replicates: the teammate's +15.4 % is one run per arm. A re-run on different nodes reached 34,862 (98.5 % of
35,377) after a cold first round of 33,793. On that cluster the teammate estimated the decode cold-start penalty at about 5-10 % (decode step
11-22 % slower at equal load in a cold round), and closed-loop mix drift (mean ISL) is above 3 % per run on our side. So the +15.4 % is far larger than the noise, but
the exact size is uncertain to a few percent. Two further confounds inside the a1-wb -> a1-spf pair (both from the
teammate's own later analysis): (1) a1-wb was the 3rd and a1-spf the 4th round after the decode restart, and the
teammate's step-time model puts a1-wb decode steps at 1.020x and a1-spf at 0.995x of the fitted value, so a part of the
gain may be decode warm-up rather than SPF (size not separated); (2) both runs used a prefill without the EAGLE flags, so
the decode's draft layer read uninitialised KV (root-caused 2026-10-21); the teammate then retired those numbers as a
baseline and set a new one, a5-pmtp 34,582 (SPF + prefill EAGLE flags). No fcfs run exists on that fixed config, so the
SPF delta on it is **not measured**. On our stack the SPF contribution is **unknown**: ppdc1 changed 7 items at once
(the round's change list: PP4 prefill, SPF, write_back, no offloader, prefill mem 0.88 / max-running 256, decode
empty_cache, decode max-running 96); only write_back was later ablated (neutral at C56).

## Environment
- Hardware: <prefill-node> and <decode-node>, 8x MI355X (288 GB HBM) each, RDMA NICs, KV over Mooncake RDMA. The
  teammate's 2P1D used 16 GPUs on another <cluster>: 2 prefill instances TP4 + 1 decode TP8.
- Software: ${IMAGE} (SGLang v0.5.21-based ROCm image + local patches) for the teammate's runs. Our PP4 stack used a
  SGLang v0.5.22-based image + local overlay (sglang commit 93034eba91 overlay for the DCP rounds). The SPF code read
  here is from that v0.5.22-based tree. The policy logs itself as "Experimental". A GitHub code search of upstream
  sglang (default branch, 2026-10-29) finds `shortest-prefill-first` in `srt/managers/schedule_policy.py` and
  `srt/arg_groups/fields/schedule.py`; whether the upstream implementation is identical to the code read here was
  **not compared**. If your version lacks it, port `_sort_by_shortest_prefill` + `shortest_prefill_chunk_limit`
  (see `items/code/spf-mechanism.md`).
- Workload: AgentX agentic traces (closed loop, concurrency C). Throughput metric is tok/s/chip = (input incl. cache
  hits + output) / wall / all P+D GPUs.
- Details: `items/env/environment.md`.

## Watch out
- **Starvation, no aging.** SPF reorders only by remaining uncached work, with ties broken by arrival time. Long cold
  requests can be pushed back again and again: TTFT max 685 s at C176 and 1,182 s at C192 (client timeout 900 s). The
  tail grows with concurrency. At higher C it can turn into failures. `hrrn` (token-based aging) is the fallback.
  Neither the hrrn A/B nor SPF+aging was run.
- **SPF moves the bottleneck to decode KV.** With the `early` decode allocation, a request holds decode KV from arrival
  until its transfer is done. At C192 the requests waiting for transfer filled decode KV (KV > 90 % 61.9 %) and the
  score fell 4.7 % vs C176. Re-find the concurrency knee after enabling SPF.
- **Reordering is not free in PD.** Delaying a long request extends the time its preallocated decode input KV sits
  idle. An earlier analysis therefore deferred a "reserve prefill share for short requests" experiment. That was a
  priority call and an inference, not a measurement. SPF later measured positive, so verify by experiment, not by
  argument. A "short miss" is not a "short input": a continuation turn with 3k new tokens may still pin 130k tokens of
  decode KV.
- **Single-run, second-hand.** +15.4 % is one teammate run per arm on a different topology (2P1D TP4/DPA prefill). On our
  PP4 prefill SPF was adopted inside a 7-item bundle and never ablated. Do not quote +15.4 % for a PP prefill.
  Per an atom from our DCP campaign notes (not re-checked against its source), the InferenceX GB300 recipe leaves the
  policy at its default, so SPF is not part of that public reference config (unverified).
- **Session affinity is what creates the HOL.** The router pins a session's continuation turns to the rank that holds
  its prefix. Moving them to an idle rank would lose the prefix (thousands of tokens become a hundred thousand). SPF
  only reorders within a rank, so it keeps locality. Only cold requests can be balanced across ranks (router-side
  "cold placement" was proposed and not measured).
- **Prefix caching required**, else a startup ValueError. The chunk cap only acts when the per-round budget is
  >= 2 pages and a shorter waiting request exists. Only one unfinished chunked request is tracked, so a second
  over-limit request is refused for that round (code read).
- **Do not read p50/p90 of new tokens per batch.** At small chunks they sit at the chunk cap. Use the mean, the
  full-chunk fraction and the effective-compute counter (see Sub-items).
- **Simulated acceptance is not correctness.** All rounds here ran simulated MTP acceptance. The teammate's
  correctness gate ran only on an earlier FCFS config.
- **Decode warm-state confound.** Compare SPF with a prefill-only restart, as the teammate did. A full restart puts a
  cold decode (teammate estimate about 5-10 % lower score) into the comparison. The teammate later root-caused that
  cold/warm gap: the prefill ran without the EAGLE flags, so no draft-layer KV was transferred and the decode's draft
  indexer read uninitialised KV (zeros when fresh -> slow top-k). Fix: give the prefill the same speculative flags as
  the decode (our best stack does). With that fix, the first round after a decode restart was already warm. Even with
  prefill-only restarts, decode warm-up drift between consecutive rounds remains a confound (see Result).

## Open directions
GLM-5.2 numbers here are priors, not rules.
- Not tried / not isolated: SPF was never ablated on our PP4 prefill (ppdc1 7-item bundle, llr37 best stack), so an
  `fcfs` vs SPF pair on the best stack is still open; the teammate's fixed config (a5-pmtp, prefill EAGLE flags) has no
  `fcfs` pair either. No `hrrn` A/B, no SPF + aging. "Reserve share for short requests" was deferred by argument
  (open); router cold-request placement was proposed, not measured; padding efficiency is unknown.
- When the conclusion could flip (inference from the measured counters): the gain came from HOL inside a rank (49 % of
  busy time owned by one long cold request, 38 % idle-while-queued seconds). A workload without huge cold first turns,
  a prefill whose queue is already short (PP4 x TP1 cut queue p90 to 0.14 s, see `prefill-pp4-tp1`), or a chunk budget
  large relative to cold turns leaves little to reorder. Where decode KV binds (larger KV cell, less HBM, higher C),
  SPF can turn negative as at C192 (-4.7 %). A client timeout tighter than 900 s turns the no-aging tail into failures.
- If this lever stalls: re-diagnose the binding stage (`bottleneck-localization`) and consider structural options:
  prefill parallelism (`prefill-pp4-tp1`), P:D ratio / instance count (`shape-pd-ratio-instances`; 2P1D wins above
  ~C88 per the teammate), decode-side placement (`router-r2-decode-demand`), decode KV headroom
  (`decode-kv-capacity`), and the `prefill-complete-policy` handoff.
- Cheap analysis before a GPU run on a new model/engine:
  - Code (open with LSP/serena): `srt/managers/schedule_policy.py` `_shortest_prefill_work`, `_sort_by_shortest_prefill`,
    `shortest_prefill_chunk_limit`, `_sort_by_hrrn`, `_validate_and_adjust_policy`, `PrefillAdder.add_chunked_req`;
    `srt/managers/scheduler.py` `_get_new_batch_prefill_raw`; check that your disaggregated / PP loop
    (`srt/disaggregation/prefill.py`, `srt/managers/scheduler_pp_mixin.py`) reaches `get_new_batch_prefill`.
  - Upstream: `gh search issues|prs` on sglang for "shortest-prefill-first", "hrrn", chunked-prefill starvation. No GLM-5.2
    issue/PR exists for this lever; a code search (2026-10-29) found the policy upstream, parity not compared.
  - Logs/metrics: per-rank `Prefill batch` lines (#new-token mean, full-chunk and single-request shares, runs of >= 5),
    `num_queue_reqs` per rank, idle-while-queued seconds, decode KV > 90 % share and prealloc wait.
  - Decision (inference): small single-request share and near-zero idle-while-queued -> the A/B is unnecessary; a large
    share (teammate 49 %) with decode KV mostly below 90 % -> the A/B is decisive and worth the GPU hours.

## Mechanism (evidenced)
Code read (SGLang v0.5.22-based tree, `managers/schedule_policy.py`, `managers/scheduler.py`):
- Sort key of the waiting queue: `(rid in temporary_deprioritized, max(1, len(input) + len(output) - num_matched_prefix_tokens), wait_queue_entry_time)`.
  The shortest remaining uncached work goes first, and matched prefix (radix and HiCache host hits) counts as cached.
- Chunk compression: when a chunked request is continuing, `shortest_prefill_chunk_limit` walks the sorted waiting
  queue. For every waiting request whose work is smaller than the chunked request's remaining work, it reserves
  page-rounded tokens (up to budget - 1 page). It then caps the continuing chunk to `(budget - reserved)` (page
  aligned) via `PrefillAdder.chunked_req_limit`. In the same round the short requests fit next to the long one.
- Both the disaggregated prefill event loop and the PP event loop call `get_new_batch_prefill`, which applies this cap
  (code read of the call sites).
- `hrrn`: ratio = 1 + (processed_tokens - arrival_processed_tokens) / uncached. This is aging in "tokens processed
  since arrival", recorded on the disaggregated prefill path.
Experiment (teammate): single-request full-chunk share 49 % -> 23 %, idle-while-queued 38 % -> 9 %, queue
10.9 -> 3.25 s, decode running/rank 8.35 -> 9.79. The chain "shorter prefill queue -> fewer decode requests holding KV
while waiting for transfer -> more decode running" is the teammate's reading of those measured counters.

## Sub-items
### HOL diagnosis: per-rank prefill analysis (method, teammate tool)
Teammate 2P1D a1-wb C176 (fcfs) measured prefill busy about 65 % but a queue of 10.9 s. Per DP rank: new-compute
2.4-3.1k tok/s (max/min 1.29x), busy about 56-69 %, mean queue 3.0-6.4, p90 11-19. 49 % of prefill busy time (60 % of
new-compute tokens) was one request filling the whole 8192-token chunk. Per rank per hour there were 28-49 runs of
>= 5 consecutive single-request full chunks, the longest 26-92 chunks (92 chunks about 175 s). In 38 % of the seconds
one rank was idle while another queued >= 5. Median max-min queue spread over 8 ranks was 15 (p90 21). Rule: **low
prefill utilization with a long queue means scheduling (HOL), not capacity.** Measure the exclusive-segment share and
idle-while-queued before choosing between policy, routing or capacity. The teammate's theoretical ranking at that point
(inference, not measured): SPF +8-15 % expected, C144 about -6 %, prefill_complete about +2 %, hrrn as fallback (it
does not compress the running chunk), cold-request placement in the router third.

### Prefill admission order (PrefillAdder), why short requests wait (code read, second-hand)
Every round, a continuing `chunked_req` is added first and charged to the per-rank chunk budget. Only then is the
waiting queue walked in policy order. Gates: request slots, KV budget after locking the reused prefix, input-token
budget, the per-rank chunk budget (shared by all requests in the round), and others. A non-CONTINUE return stops
admission. So under `fcfs` a long-miss request continuing its chunks can take the whole budget for many rounds
(observed: miss >= 32K requests averaged 18.80 / 24.57 chunks at C80 / C112 on an 8-rank 4K-per-rank setup).
`--chunked-prefill-size` is global and is divided by the DP size under DP attention (32768 = 4096/rank at DP8).

### Measuring prefill batch efficiency (method, second-hand)
Use the per-rank `Prefill batch` log `#new-token` mean (cached prefix excluded), the full-chunk fraction (batches with
`#new-token` >= chunk budget) and `prefill_effective_tokens_total{mode=input}` deltas (excludes recomputed tokens).
p50 and p90 sit at the chunk cap (4096) and hide differences. Examples: an 8K chunk raised the mean 3433 -> 5768 (+68 %),
the full fraction fell 72.20 % -> 55.32 %, and there was no gain. One variant raised effective compute 15.59K -> 24.33K
tok/s but decode running fell 36.62 -> 23.61 (teammate's reading: the prefill was busy recomputing after misses rose). A fuller batch is workload, not efficiency. Pair it
with completions and miss work. No per-forward padded shapes were saved, so padding efficiency is unknown.

### Deferred: reserving prefill share for short requests (pitfall / decision)
On 2026-09-23 (8P8D-style DP8 setup, C80 / C112) the teammate removed a planned "reserve share for short requests /
change chunk continuation order" experiment. The reason: at fixed compute it only redistributes latency, and the
delayed long requests keep their preallocated decode KV idle for longer, which could worsen decode prealloc blocking
and push back on prefill bootstrap. The teammate labeled this a priority judgement, "not proven harmful". SPF (which
does exactly this kind of reordering plus chunk compression) later measured +15.4 % on a 2P1D stack. Lesson: account
for downstream resources held by delayed requests, and then **measure**. Prefer levers that cut real service work
(misses, kernel time) when the HOL counters are not high.

## Sources
- Teammate 2P1D v0.5.21 campaign (2026-10-19..21), RESULT doc sections 2.7-2.11, 2.13-2.14 and the experiment table;
  operations STATUS 2026-10-19.
- Teammate 8P8D-style C80/C112 tracing analysis (2026-09-22/23), SCHEDULING-QA sections 7.3, 7.5, 7.6;
  RECOVERY-AND-FINDINGS section 9; DYNAMO-SCHEDULING-AND-CACHE-RESEARCH section 4.1.
- Teammate experiment summary (2026-10-08), DIMENSION-ANALYSIS dimension 1.
- Pack-up ppdc-pp4-dcp4 (2026-10-23): README result table, opt.readme.md row 2 (`DCPX_SPF=1`), prefill server_info
  audit (`schedule_policy: shortest-prefill-first`).
- Pack-up llrepro-c104-tail (2026-10-28): scripts/worker.sh prefill args (PP4 + SPF), site envs (PP4_CHUNK=8192).
- User analysis of the teammate kits (2026-10-22), section 3 B 9.
- Code read: SGLang v0.5.22-based overlay, `srt/managers/schedule_policy.py` (`_shortest_prefill_work`,
  `_sort_by_shortest_prefill`, `shortest_prefill_chunk_limit`, `_sort_by_hrrn`, `_validate_and_adjust_policy`),
  `srt/managers/scheduler.py` (`_get_new_batch_prefill_raw`), `srt/disaggregation/prefill.py`
  (`arrival_processed_tokens`), `srt/managers/scheduler_pp_mixin.py`.
