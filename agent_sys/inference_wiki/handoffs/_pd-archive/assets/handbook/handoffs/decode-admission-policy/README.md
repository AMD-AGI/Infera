# Decode admission / allocation policy (runshare cap, prefill_complete) — rejected

## Purpose

What this node is: the branch about **when and how the decode leg of a PD-disaggregated SGLang deployment reserves KV
for an incoming request**, and the two attempts to change it on GLM-5.2:

1. a custom decode in-flight KV cap ("runshare", covered inline below), and
2. SGLang's late-allocation policy `--disaggregation-decode-allocation-policy prefill_complete` (child handoff
   `prefill-complete-policy`).

Both were rejected. The branch also records the stock admission rule (code read) and the one stock admission knob that
was kept as neutral (`SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`).

Bottleneck it targets: decode KV capacity consumed by requests that are **not decoding yet**. Under SGLang's default
`early` policy (and `optimistic_prefill_attempts 0`), the prefill does not start a request until the decode has
allocated that request's whole prompt KV, so the decode reservation lasts prefill queue wait + chunked prefill compute
+ KV transfer (code read, `prefill.py:516-525`, `decode.py pop_preallocated`). On long-context agentic traffic
(mean ISL ~129-149k tokens in these runs) this "transfer-held" KV reached 0.59-0.71 of a decode DP rank's pool at peaks
in the C44 observation run X1 (5 s /metrics sampler; per-DP max 0.67-0.84 over the C40/C44 decode-log windows), but it
held more than half a DP pool only 0.3-5.1 % of the time.

Transferability: **[agnostic SGLang PD]**. The lifecycle (early reservation pins decode KV through the prefill
pipeline) applies to any model on SGLang PD with Mooncake; the formula details, validator rules and line numbers are
SGLang v0.5.21-era specific.

Takeaway for a new model: **first measure who holds decode KV (running vs in-flight transfer) and whether anything is
actually blocked or retracted; only then touch admission.** On GLM-5.2, transfer-held KV was large at peaks, but
decode never retracted a request (0 retractions in every v0.5.21 run checked). At C40/C44 the decode prealloc queue was
empty 100 % of the time and a Little's-law split put the TTFT on the prefill/transfer side (measured); at C56/C64 decode
`token_usage` reached 0.91-1.00 per DP rank, still with 0 retractions, and the limiter was not decomposed (open). Neither
capping in-flight KV (runshare: -3.8 % with a FIFO cap at C40, -2.2 / -0.3 % with skip + anti-starvation at C56 / C64,
single runs) nor allocating late (prefill_complete: must be set on both legs, forces prefill HiCache `write_back`, the
v0.5.21 validator rejected attention DP until a one-line fix; sign flipped between fresh and warm runs; teammate -4.0 %
measured on a cold decode, ~+1 % by their warm-decode model estimate (a model, and its cold factor was later
re-attributed to a missing-MTP-args prefill), i.e. ~0 [second-hand]) raised throughput. If you cap, avoid
a FIFO break on heavy-tailed prompt sizes, run a same-node no-patch control, and check the cap engages with a synthetic
burst before scoring.

## Tree position

- Parent handoff: `decode` - Decode leg (ancestors: `root` - PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: `prefill-complete-policy` - Late decode allocation: `--disaggregation-decode-allocation-policy
  prefill_complete` (rejected).
- Sub-items covered inline (see "Sub-items"): `runshare-inflight-cap` - 'runshare' decode in-flight KV cap (Track B):
  running requests keep >= 50 % of decode KV (rejected); its edge `verified-by -> correctness-gates`.
  Also inline (facets of this node, not tree nodes): the stock admission formula, retraction mechanics, the
  `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION` knob, the upstream landscape.
- Cross-links (edges from tree.final.json):
  - `related -> hicache-write-policy` (prefill_complete forces prefill HiCache `write_back`).
  - `interacts -> decode-kv-capacity` (the admission rule decides how much of the decode KV pool running requests
    actually get; sizing the pool is that node's subject).

## How to run

An admission change costs scored GPU hours and a scheduler patch, so start with the cheap analysis in "Open
directions" (code read, upstream search, the decode KV-holder measurement = step 0 of the guide); run an experiment only
when it can discriminate between named hypotheses. Then walk the guide top-down to the first row whose condition you
actually measured. The steps below are a minimum bar to guide you, not a checklist to polish. `items/command` holds the diagnostic greps, the CLIP knob, the runshare overlay with
its burst smoke and the A/B steps; the late-allocation recipe is in the child handoff `prefill-complete-policy`.

### Decision guide (which lever applies when, in what order)

| step | condition you measured | action | measured effect on GLM-5.2 | where |
|---|---|---|---|---|
| 0 | always | Measure decode KV holders per DP rank: `token usage`, `pre-allocated usage`, `#prealloc-req`, `#transfer-req`, `#running-req`, `#retracted-req`; transfer-held share = (used - running KV) / pool | X1 C44: transfer-held p50 0.06-0.09, p90 0.33-0.45, max 0.59-0.71; `#prealloc-req` always 0; 0 retractions | this README, Mechanism |
| 1 | no retractions, `#prealloc-req` ~0, decode not the binding leg | **Do nothing on admission.** Find the binding leg first (prefill queue, transfer) | C40/C44: TTFT sat on the prefill/transfer side (Little's law); runshare at C40-C64: no gain (C56/C64 limiter not decomposed) | Sub-items |
| 2 | decode KV binds and many requests wait in prealloc | Cheap stock knobs first: `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION` (lower per-request max-new-tokens reserve); decode memory fraction / graph set (`decode-kv-capacity`) | CLIP=8: +0.35 % single run (inside noise), kept as neutral | Sub-items |
| 3 | decode KV binds, its holders are transfer-queue requests, KV transfer is much faster than prefill compute, validator allows your shape | Try `prefill_complete` on both legs with its own control (forced prefill `write_back`) | same-node C48: -5.6 % fresh / +4.4 % warm vs control (1 replicate each); C64 10,480; teammate -4.0 % at C192 | child `prefill-complete-policy` |
| 4 | a specific failure mode is observed (retraction storms, admission stalls) and no stock policy fits | Custom in-flight cap with **skip + anti-starvation** (not FIFO break), synthetic burst smoke, same-node no-patch control | v1 FIFO: -3.8 % at C40 warm; v2: -2.2 % (C56) / -0.3 % (C64) vs no patch | Sub-items `runshare-inflight-cap` |

### Comparison of the branch's headline results

| item | type | reference | value | delta | conc | status | evidence |
|---|---|---|---|---|---|---|---|
| runshare v1 (FIFO break), pc40c A2 | inline | e2g A2 22,114 | 21,271 | -3.8 % | 40 | rejected | experiment, n=1 |
| runshare v2 (skip + 5 s), tb56 A2 vs tb56n A2 | inline | 18,016 | 17,611 | -2.2 % | 56 | rejected | experiment, n=1 |
| runshare v2, tb56 A3 vs tb56n A3 | inline | 15,108 | 15,070 | -0.3 % | 64 | rejected | experiment, n=1 |
| prefill_complete, pc48b vs pc48e | child | 19,313 / 19,158 | 18,225 / 20,002 | -5.6 % / +4.4 % | 48 | rejected (inconsistent) | experiment, n=1 per arm |
| prefill_complete, teammate 2P1D | child | early C192 33,698 | 32,339 | -4.0 % | 192 | rejected | second-hand |
| `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`, llr14 | inline | llr13 42,892 | 43,043 | +0.35 % | 80 | neutral (kept) | experiment |

### Knobs

| knob | leg | default | what it does | used here |
|---|---|---|---|---|
| `--disaggregation-decode-allocation-policy {early,prefill_complete}` | both | `early` | when decode reserves KV | `early` everywhere except the child's runs |
| `optimistic_prefill_attempts` | prefill | 0 in our server-info | 0 = prefill waits for decode allocation under `early` | not changed |
| `--num-reserved-decode-tokens` | decode | 512 | growth reserve per active request in the admission budget | default (harness never set it) |
| `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION` | decode | 4096 | clips max_new_tokens in the admission estimate | 8 from llr14 on |
| `--disaggregation-decode-retraction-backup` | decode | `cpu_tensor` on HIP | how retracted KV is backed up | default |
| `SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE` / `_TIMEOUT` | decode | True / 30 s | aborted transfers keep device KV until ACK, not counted in `pre-allocated usage` | default |
| `LOCAL_DECODE_RUNNING_KV_SHARE` (local patch) | decode | 0 = off | runshare cap: non-running KV + candidate < (1 - SHARE) x pool | 0.5 |
| `LOCAL_RUNSHARE_MAX_WAIT_S` (local patch, v2) | decode | 5 | skip until the head blocked request waited this long, then FIFO break | 5 |

(The local patch's env names are shown with a neutral `LOCAL_` prefix in this handoff; the original carried a personal
prefix.)

### Procedure (ordered)

1. Read the engine's decode admission function (in SGLang: `DecodePreallocQueue.pop_preallocated` and
   `_allocatable_token_budgets`) and write down: when KV is reserved relative to prefill start, the per-request reserve,
   whether in-flight KV can be retracted, what stalls when a request is retracted.
2. Record the effective defaults of the admission knobs your harness does not pass (allocation policy, reserved decode
   tokens, CLIP, host-receive threshold).
3. On the reference stack, sample decode `/metrics` every 5 s and grep the decode scheduler log; compute the
   transfer-held share (used minus running KV) per DP rank, its p50/p90/max, and count retractions and prealloc waits
   (`items/command` section 1).
4. Apply the decision guide above. For an admission change, a dryrun + token-diff (only the admission change differs)
   and a functional smoke sized to actually reach the cap/policy (`items/command` section 3) are cheap and catch most
   setup errors; then score fresh (A1) and warm (A2) runs against a same-node no-patch control, with replicates when the
   delta is near the noise band.
5. Read next to the score: qps, TTFT mean/p50/p95, mean ISL (the closed-loop mix drifts), decode running batch,
   pre-allocated usage, cap/policy activity counters.

Decision guidance: a change is worth keeping when the warm gain is outside the replicate band, the mechanism shows up
(the decode running batch grows, or retractions/admission stalls disappear) and TTFT does not absorb the gain. If
decode never retracted and `#prealloc-req` was ~0 in the reference, expect no gain and spend the runs on the binding
stage instead. If several such changes land inside the noise band, step back to the structural options in "Open
directions" rather than tuning the cap further.

## Result

Score = AgentX closed-loop total tok/s per GPU over all P+D GPUs (`request_metrics.throughput.per_gpu.total_tput_tps`),
3600 s windows, simulated MTP acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`, correctness waived). A1 = fresh stack (first
bench), A2 = second bench on the warm stack after a cache flush (the scored one in that campaign), A3 = third.
Run labels: e2g = the same-node C40 reference recipe of 2026-10-12 (v0.5.21, P4D4, prefill HiCache 450 GB); e2j = a
sibling recipe; X1 = a C44 observation run on the warm e2j stack; pc40c / pc40d = runshare v1 / v2 rounds at C40;
tb56 / tb56n = runshare v2 / no-patch rounds at C56/C64 on one node; pc48b / pc48e / pc64 = the child's runs;
llr13 / llr14 = rounds of the later 4+4 (PP4 prefill + DPA4 decode) campaign.

| run | change | reference | value (tok/s/chip) | delta | conc | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|---|
| X1 | none (observation) | same stack C40 21,681 | 21,773 | +0.4 % | 44 | same-node P4D4, v0.5.21 | 2026-10-12 | info | experiment |
| pc40c A1 (fresh) | runshare v1, SHARE 0.5 | fresh band 19,335-20,371 | 20,361 | top of band | 40 | same-node P4D4 | 2026-10-12 | info | experiment |
| pc40c A2 (warm) | runshare v1, SHARE 0.5 | e2g A2 22,114 | 21,271 | -3.8 % | 40 | same-node P4D4 | 2026-10-12 | rejected | experiment |
| pc40d A1 (fresh) | runshare v2, SHARE 0.5, wait 5 s | fresh band 19,335-20,371 | 20,680 | above band top | 40 | same-node P4D4 | 2026-10-12 | open (A2 never run) | experiment |
| tb56 A1 (fresh) | runshare v2 | tb56n A1 17,791 | 17,545 | -1.4 % | 56 | same-node P4D4, HiCache ratio 1.5 | 2026-10-13 | rejected | experiment |
| tb56 A2 (warm) | runshare v2 | tb56n A2 18,016 | 17,611 | -2.2 % | 56 | same | 2026-10-13 | rejected | experiment |
| tb56 A3 (warm) | runshare v2 | tb56n A3 15,108 | 15,070 | -0.3 % | 64 | same | 2026-10-13 | rejected | experiment |
| pc48b A1 / A2 | prefill_complete (child) | pc48e 19,313 / 19,158 | 18,225 / 20,002 | -5.6 % / +4.4 % | 48 | same-node P4D4 | 2026-10-13 | rejected (inconsistent) | experiment |
| pc64 A1 | prefill_complete (child) | pc48b A1 18,225 (C48) | 10,480 | -42.5 % | 64 | same-node P4D4 | 2026-10-14 | rejected | experiment |
| teammate a1-pcwb | prefill_complete (child) | early SPF C192 33,698 | 32,339 | -4.0 % | 192 | 2P1D, other cluster | 2026-10-20 | rejected | second-hand |
| teammate a1-spf C192 | none (early policy, more lanes) | same stack C176 35,377 | 33,698 | -4.7 % | 192 | 2P1D, other cluster | 2026-10-20 | info | second-hand |
| llr14 | decode `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | llr13 42,892 | 43,043 | +0.35 % | 80 | 4+4 PP4 prefill + DPA4 decode | 2026-10-24 | neutral (kept) | experiment |
| llr14r | replicate of llr14 | llr14 43,043 | 42,366 | -1.6 % | 80 | same | 2026-10-24 | info | experiment |

More detail per runshare run (from the pack-up CSVs): pc40c A2 qps 1.160 vs e2g 1.181, TTFT mean 6.17 vs 5.30 s;
tb56 A2 vs tb56n A2: qps 1.053 vs 1.041 (+1.2 %), mean ISL 132,674 vs 137,357 (-3.4 %), TTFT mean 31.08 vs 30.09 s,
p50 18.56 vs 22.38 s, p95 98.68 vs 92.78 s, TPOT 12.80 vs 12.54 ms. In tb56/tb56n decode `token_usage` max was
0.91-1.00 per DP rank in every run, 0 retractions; decode `pre-allocated usage` max 0.50 with the patch vs 0.98 without.

Noise band and replicates: every runshare cell is n = 1. Four warm C40 replicates of the e2g recipe on one node spanned
21,681-22,114 (2.0 %); fresh (A1) runs on that node spanned 19,335-20,371. So -2.2 % at C56 is about the size of the
warm spread; whether it is noise is not measured. v1's -3.8 % is -1.9 % against the lowest warm replicate. The llr14
config: mean of 2 = 42,705 (pack-up README) / config mean 42,689 over 3 runs (ledger); run-to-run spread at C80
>= 1.6 % in that round, ~+-0.9 % over 3-run sets later.

Teammate C192 caveat: the C176/C192 numbers came from a stack whose prefill was later found to run without the MTP args
(decode draft layer read uninitialized KV; see `prefill-complete-policy`), so the absolute values carry a "cold decode"
factor; the C192 -4.7 % reading (decode KV filled by waiting-for-transfer requests: 5.2 -> 7.6 per rank, time with KV
> 90 % 27.5 % -> 61.9 %, TTFT mean 10.7 -> 18.0 s) is the teammate's [second-hand].

## Mechanism (evidenced)

Code read of the v0.5.21-era image `srt/disaggregation/decode.py` (md5 bd1e5fe7...), with an adversarial verify pass,
plus measured decode logs/metrics:

- **Admission formula** (`pop_preallocated`, `_allocatable_token_budgets`): a prealloc request gets its whole prompt KV
  (page-aligned) when
  `free - max(512 x n_active, need_single) [- 512 x last_prebuilt_bs] - retracted_need >= max(alloc + 512,
  len(input) + min(max_new, 4096) - sum_running(in + out))`, with `n_active = running + transfer(device) + waiting +
  admitted-this-call`, 512 = `--num-reserved-decode-tokens`, 4096 = `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION`. The scan
  is FIFO and **breaks on the first misfit** (head-of-line). `need_single` goes <= 0 with >= 2 non-trivial running
  requests, so the flat 512/request reserve binds; `retractable_tokens` lends running KV to new admissions on the
  assumption that running requests can be retracted. There is no share split between running and in-flight KV, and
  no v0.5.21 flag expresses one (`num_reserved_decode_tokens`, `extra_slots`, `max_running_requests` are per-request
  or count caps). A teammate's independent read gives the same two-threshold form (T1 = input + 512, T2 = input +
  clipped output - retractable) [second-hand, consistent with ours].
- **Early pinning**: with `early` + `optimistic_prefill_attempts 0`, the prefill bootstrap queue does not start a
  request until decode allocated (`prefill.py:516-525`), so decode KV is held for prefill wait + compute + transfer.
  Measured (X1, C44): decode-log `pre-allocated usage` max 0.73 (> 0.5 on 373 of 8,892 log lines); on DP1 seven
  transfer requests held 0.71 of the pool for >= 20 s while running requests held 0.03-0.06. At C44 nothing was
  blocked or retracted. Across the v0.5.21 C40/C44 decode logs the transfer-queue share per DP reached p99 0.46-0.66,
  max 0.67-0.84, yet exceeded 0.5 of a DP pool only 0.3-5.1 % of the time; per-DP used KV stayed at max 0.79-0.96 and
  the prealloc queue was empty 100 % of the time (admission never bound at decode mem 0.95). From C40 to C44 only
  transfer-queue KV grew (mean node `#transfer` 5.0 -> 10.1; running KV flat), and a Little's-law split (closing to
  0.1-0.2 s) gave TTFT mean ~= decode transfer-queue residence + ~0.8 s, residence 4.2-5.0 s at C40 warm -> 8.35 s at
  C44, i.e. the prefill/transfer side set TTFT there (measured). The split of `used - decode_sum_seq_lens` into
  "transfer-held" vs page round-up/reserve is an inference (gauge semantics read from code, not separately measured).
- **Retraction** (`retract_decode`, `schedule_batch.py:3269-3352`): only running requests are retractable; transfer-queue
  KV is not. It retracts >= 1 and keeps >= 1 (fewest output tokens first, then longest input). On HIP the backup is a
  synchronous D2H `cpu_tensor` copy. While `retracted_queue` is non-empty, `process_decode_queue` returns early
  (`decode.py:3215-3217`): new admissions **and** `pop_transferred` stop, and under `early` the prefill stalls too.
  An adversarial verify pass of the code read found that draft (MTP) KV appears not to be backed up; whether that
  causes harm was not verified. 0 retractions were observed in all v0.5.21 decode-mem-0.95 runs.
- **Hidden holders**: deferred decode KV release (`SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=True`, 30 s) keeps
  aborted transfers' device KV until ACK and is not counted in `pre-allocated usage` (X1 max 0 such requests). Hence the
  runshare patch derives non-running KV as pool used minus running KV.
- **Metric gaps**: `sglang:pending_prealloc_token_usage` is never assigned (always 0); decode `/metrics` pool gauges are
  refreshed only by decode batches and read 0 during warm-up (max_tokens=1).
- Why the runshare cap lost (inference, not a separate experiment): under `early` a blocked request cannot start
  prefill, so a FIFO break behind a ~0.7 M-token prompt delays every request behind it (71-83k blocked checks per DP in
  the profiling hour, blocks in 4-10 of 60 minutes) -> TTFT +0.9 s -> closed-loop qps -1.8 %. At C40/C44 the
  prefill/transfer side set TTFT (Little's law above), so a decode-side cap was expected to move the wait (to the decode
  prealloc queue or the prefill queue) rather than shorten it [inference in the source analysis, not tested]. At
  C56/C64 decode `token_usage` was 0.91-1.00 with 0 retractions in both arms and the per-phase residence was not
  decomposed; why v2 did not help there is not established.

## Sub-items

### `runshare-inflight-cap` - 'runshare' decode in-flight KV cap (Track B): running requests keep >= 50 % of decode KV (rejected)

- Rule (a project-owner directive, 2026-10-12): admit a prealloc request onto a decode DP rank only if
  (requested + KV already held) - KV held by running requests < 50 % of the pool, so a slow prefill cannot let
  transfer-queue requests hog decode KV.
- Patch (decode-only runtime file overlay over `srt/disaggregation/decode.py`, ~60 added lines,
  `items/code/0001-runshare-v2-decode-inflight-cap.patch`): in `pop_preallocated`,
  `used = pool - allocator.available_size()`, `running = sum(running_batch.reqs[*].kv.kv_allocated_len)`,
  `nonrunning = used - running` (covers in-flight, arrived-not-batched, deferred releases, page slack); admit iff
  `nonrunning + required_alloc_tokens < (1 - SHARE) x pool`; `nonrunning` grows with each admission in the same call.
  Rebootstrap (retraction recovery) is exempt; a request may always enter when the transfer and waiting queues are
  empty (progress escape). Logs `LOCAL-RUNSHARE block` every 100th block per rank.
  - v1: break the scan on the first non-fitting request (stock FIFO semantics).
  - v2: skip it (smaller ones behind may enter) until the oldest blocked request waited > `LOCAL_RUNSHARE_MAX_WAIT_S`
    (5 s), then FIFO break (anti-starvation).
- Functional smoke: 64 x ~231k-token prompts (64 x 200k words, 16 parallel). Cap held: decode `pre-allocated usage` max
  0.50 (v1) / 0.42 (v2), 64/64 ok, 0 faults; v2 `stop` engaged after 78-152 s waits. A first burst of 64 x 69k tokens
  never reached the cap (in-flight max 0.25-0.30): size the smoke so it must hit the cap.
- Scored: v1 C40 warm -3.8 %; v2 C40 fresh 20,680 (warm A2 never run: the driver host was lost); v2 vs no patch on one
  node (q1 config: prefill mem 0.88, decode mem 0.95, max_running 96, with HiCache ratio 1.5 = 3,649,664 host tokens per
  rank): C56 A2 -2.2 %, C64 A3 -0.3 % (table above). The cap was busy throughout: 266,980 block log lines (74,670
  `skip`, 192,310 `stop`), i.e. ~26.7 M blocked checks summed over 4 DP ranks [x100 inferred].
- The cap fires constantly during AgentX warm-up (max_tokens=1, decode idle): ~2.6 M blocked checks in 14 min behind
  0.69-0.70 M-token prompts; benign but noisy, hence the rate-limited log.
- The project owner's expectation "less regression at C56/C64 than the old sweep" was not met and not measurable (no
  C40 point at that config on that node; the old sweep differed in SGLang version, topology, decode mem, max_running,
  DSA backend). Work stopped 2026-10-14.
- Edge `verified-by -> correctness-gates`: this patch changes only admission order/timing, but any scheduler patch must
  pass the correctness gates before a perf stack keeps it; the runshare runs used simulated acceptance and no gate was
  run on them.

### Stock admission knob: `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION`

Code read: the admission estimate reserves `min(max_new_tokens, CLIP)` per request (default 4096; `decode.py:494,1534,
1976,2100`), ~1-2 % of KV at 10 requests per rank, so a small effect was expected. Setting 8 on the decode (an idea
from an InferenceX GB300 recipe) gave llr14 43,043 vs 42,892 (+0.35 %, inside noise), replicate 42,366; ledger status
NEUTRAL-KEPT (kept in the stack although within noise). Reducing it trades admission conservativeness for retraction risk; we
saw no retractions.

### Upstream landscape (as of 2026-10-12)

GitHub searches found no SGLang PR/issue for a prealloc/in-flight token-share cap. The Q4 roadmap issue #43699 states
that decode reserves the whole destination range at bootstrap, so slow prefill occupies decode capacity; the upstream
answers are `prefill_complete` (PR #40703), host receive (PR #40238; needs dense MHA and a backend with host
destinations, so unusable for MLA/DSA + Mooncake on ROCm per code read) and future host pre-allocation. Issue #30033
(GLM-5.2-FP8 TP8/DP8) asked for worst-case admission and was auto-closed. Absence is from search only.

## Environment

See `items/env/environment.md`. Runshare rounds: same-node 1P1D P4D4 on one 8-GPU MI355X `<tuning-node>` per round
(prefill GPU0-3, decode GPU4-7, TP4 / attention-DP4 each leg), KV via Mooncake on the same node, EAGLE MTP 5/1/6,
`${IMAGE}` = SGLang v0.5.21-based ROCm image + local patches, sglang `0.5.21.dev20261008+g11b1fb21de`. CLIP knob: the
later 4+4 cross-node stack (`<prefill-node>` -> `<decode-node>`, PP4 prefill + DPA4 decode), SGLang v0.5.22-based image.
Model GLM-5.2-MXFP4 (`${MODEL_DIR}`).

## Watch out

- Simulated MTP acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`) in every run: throughput only, not correctness.
- Every runshare cell is a single run; -2.2 % is about the 2.0 % warm spread. Do not read "slightly worse" as measured.
- A FIFO admission cap on heavy-tailed prompt sizes (agentic: up to ~0.7 M tokens) creates head-of-line blocking that
  under `early` also blocks prefill start; use skip + aging if you cap at all.
- A smoke that never reaches the cap proves nothing; size the burst (here ~231k-token prompts x 64).
- Warm-up (max_tokens=1) has a different load shape: caps fire constantly and decode gauges read 0.
- Decode `/metrics` pool gauges refresh only on decode batches; `pending_prealloc_token_usage` is always 0 in v0.5.21;
  `pre-allocated usage` excludes deferred releases. Derive "non-running" as used minus running.
- The closed-loop mix drifts between runs (tb56 A2 mean ISL -3.4 % vs control): judge qps, TTFT and ISL, not the score
  alone.
- One retraction freezes admission and `pop_transferred` (and prefill under `early`): keep decode headroom so it never
  happens rather than relying on it.
- Admission diagnostics may log only part of the predicate (a teammate found a log recording only T1 while the decision
  used max(T1, T2)): "rejected" means deferred this round; read the decision code [second-hand].
- The C56/C64 runs sat far past the C48 optimum of that stack (TTFT 28-51 s); runshare at the decode-bound C96 regime of
  the final stack was never tried.
- In the tb56/tb56n launch dryrun the prefill command carries no speculative (EAGLE) args (both arms identical, code
  read of the rendered command). The child handoff records a teammate stack where exactly this made the decode draft
  layer run on untransferred KV; whether it affected the absolute numbers here was not checked.
- Open: whether runshare v2 regresses C40 warm (A2 never run); whether any admission policy helps where decode KV binds
  hard (final stack at C96: decode GPU 100 %, KV ~0.90).

## Open directions

GLM-5.2 numbers here are priors, not rules.
- **Not tried or not isolated.** runshare v2 warm C40 (A2) never ran; every runshare cell is n = 1. The C56/C64 limiter
  was not decomposed (per-phase residence), and no admission change ran at the decode-bound C96+ regime of the final
  stack (KV ~0.90, prealloc-wait ~0.59). CLIP=8 is inside noise (n = 2-3). `--num-reserved-decode-tokens`,
  `optimistic_prefill_attempts > 0` and the split of `used - running` into transfer-held vs page/reserve slack were
  never measured. Whether unbacked draft (MTP) KV on retraction causes harm, and the tb56/tb56n prefill without
  speculative args, are unchecked.
- **When the conclusion could flip (inference).** Decode retractions or a non-empty `#prealloc-req` queue on the
  reference; prefill compute much slower than KV transfer, so early reservation pins KV for long; a smaller decode pool
  per request (less HBM, non-MLA KV); a dense-MHA model on a transfer backend with host-destination support and a
  `layer_first` host layout, where host receive (PR #40238) can engage (Mooncake support was PR #43781, open; check the
  threshold semantics after PR #43407); an engine whose late
  allocation does not force prefill `write_back` or reject attention DP.
- **If this lever stalls**, re-diagnose the binding stage (`bottleneck-localization`, `bottleneck-history`) and consider
  structural options: decode KV size (`decode-kv-capacity`, `decode-mem-fraction`), P:D ratio / DEP decode
  (`shape-pd-ratio-instances`, untested here), decode layout (`decode-dpa-vs-dcp`), decode prefix reuse
  (`context-resend-decode-radix`), a host KV tier (`async-cpu-tier`), or the prefill leg (`prefill-pp4-tp1`).
- **Cheap analysis before a GPU run on a new model/base.**
  - Read (LSP/serena): `srt/disaggregation/decode.py` `DecodePreallocQueue.pop_preallocated`,
    `_allocatable_token_budgets`, `process_decode_queue`; `retract_decode` in `schedule_batch.py`; the prefill
    bootstrap gate in `prefill.py` (early vs `prefill_complete`, `optimistic_prefill_attempts`).
  - Search upstream: sglang issues #43699 (roadmap: whole-range reservation at bootstrap), #30033 (GLM-5.2 worst-case
    admission); PRs #40703 (`prefill_complete`), #40238 (host receive); any newer prealloc/host pre-allocation work.
  - Read on the reference stack: 5 s decode `/metrics` plus scheduler-log `pre-allocated usage`, `#prealloc-req`,
    `#transfer-req`, `#retracted-req`, token usage per DP rank; transfer-held share p50/p90/max; Little's-law residence.
  - Unnecessary if retractions are 0 and `#prealloc-req` is ~0 (GLM-5.2 C40/C44). Decisive if admission stalls or
    retractions appear while transfer-held KV is a large share: then A/B a policy against a same-node control.

## Sources

- pack-up v0521-decode-transfer-kvcap (2026-10-13): README result table, notes sections 1-4, patches README, v1/v2 diffs,
  REPRODUCE, results runs_summary.csv, research R1 (decode admission code) / R2 (KV occupancy from logs) / R5 (upstream)
  and their verify passes, working-process Track B (TB1-TB7, pc40c).
- pack-up v0521-runshare-highconc (2026-10-14): README result, analysis ab_tb56_vs_tb56n, results.csv, patches README,
  harness overlay config and mount list.
- pack-ups v0521-hicache-sensitivity, v0521-prefill-mem-hicache-policy, v0521-offloaderv2 (ledger copies: X1, pc40c, TB2,
  polls 2026-10-12/13); v0.5.21 conclusions document "What did not help"; patch inventory (2026-10-27) entry S08.
- pack-up llrepro-atomdyn-tune (2026-10-25): README results (llr14, llr14r), PLAN.priority item 6; optimization ledger
  row 14.
- teammate notes: 2P1D v0.5.21 result document sections 2.10-2.11; P8D8 tracing scheduling Q&A sections 6.2-6.5.
- child handoff `prefill-complete-policy`.
- upstream: sglang PR #40703, PR #40238, issues #43699, #30033.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/0001-runshare-v2-decode-inflight-cap.patch` (unreleased historical overlay, diff or raw log).
