# Measurement discipline for PD AgentX tuning

Current campaign procedure: [Hyperloom Forge and external AKLR KB](../../../../../forge-migration.md).
Use `agent-sys-kernel-forge` for new runs; historical tables retain original revisions.

Load this when you must decide whether a throughput delta on a prefill/decode-disaggregated (PD) AgentX deployment is
real, when you set up the run protocol for a new model, or when a metric "looks wrong". It condenses the measurement
lessons of the GLM-5.2 campaign (20,711 tok/s/chip at C40 on 2026-09-18 -> 48,204 mean of 3 at C104 on 2026-10-28).

Ground rules for every number below:
- Unit is the AgentX score = total tok/s per GPU over all prefill + decode GPUs ("tok/s/chip"), 3600 s window, unless
  stated. All GLM-5.2 throughput numbers use **simulated MTP acceptance** (`SGLANG_SIMULATE_ACC_LEN`): timing only,
  output text garbled by design, no correctness claim (`handoff:sim-acceptance-waiver`). The 48k stack garbles under
  real acceptance (`handoff:best-stack-garble`).
- Run ids (llr37, g3x1, e2g, ...) are labels of individual runs: llr* = runs of the 4+4 campaign that reproduced a
  teammate's kit (llr37 = the best-stack run, C104); e2* = the v0.5.21 same-node founding series; g3x1/g4x1 = the first
  cross-node P4D4 runs; ppdc* = PP4-prefill + DCP4-decode runs.
- "second-hand" = a teammate's measurement on their own deployment; "inference" = our reading, not shown by an
  experiment or a code read.

Primary handoffs: `handoff:measurement-discipline` (parent; children one-variable-discipline, live-config-verification,
noise-replicates, judge-beyond-score, metric-semantics are written inside it), `handoff:warm-stack-protocol`,
`handoff:workload-concurrency` (children score-anatomy, workload-characterization), `handoff:concurrency-sweep`,
`handoff:kernels` (children kernel-ab-protocol, kernel-profiling-graphs), `handoff:bottleneck-localization` (child
matched-load-step-time), `handoff:acceptance-measurement`, `handoff:analysis-toolkit`.

---

## 0. The rules in one screen

These rules protect one thing: that a keep / reject decision rests on a real difference. Apply them in proportion to
the decision. A candidate best or a lever you will build on deserves the full treatment; a steering run, a sweep point
or a quick probe needs only what keeps its reading honest (protocol label, one variable, the live config). They are a
minimum bar for sound decisions, not a form to complete: time spent polishing records nobody will read is wasted.

| # | Rule | Why (GLM-5.2 evidence) |
|---|---|---|
| 1 | Report **qps and mean ISL next to every score**; score ~ qps x mean ISL | ~99 % of scored tokens are input; mix varies 1-6 % per run (sec. 1, 2) |
| 2 | Fix **one run protocol** (fresh A1 vs warm A2, window length, stack position) before the first A/B and label every number with it | warm A2 scored +7.6 .. +12.6 % above fresh A1 on the same stack (sec. 3) |
| 3 | Measure the **noise band** with 2-3 unchanged replicates early; treat deltas < ~1-2 % as unresolved | same-node spread +-0.1 % .. +-1.6 %; node-to-node up to -9.3 % with identical argv (sec. 4) |
| 4 | **One variable per run** vs a named reference; dryrun + token-diff the rendered argv/env | two runs differing in six variables were once presented side by side (sec. 5) |
| 5 | **Verify the live process**, not the launch script: server_info, docker env, router Config line, positive "patched" log lines | several "proven" knobs were no-ops (sec. 6) |
| 6 | **Judge beyond the score**: qps, ISL, TTFT/TPOT quantiles, prefix hit, stage histograms, matched-load step time | decode mem 0.95: score -3.7 % but qps +2.4 %, TTFT p90 -36 % (sec. 7) |
| 7 | **Re-sweep concurrency** after a structural win or a large capacity / step-time change (small knobs: probe one point above the peak periodically); bracket the peak | peak moved C40 -> C56 -> C72-80 -> C96 -> C104 (sec. 8) |
| 8 | Know what each **metric/gauge** measures before reading it | dead gauges, stale gauges, wrong per-GPU denominators (sec. 9) |
| 9 | **Kernel A/B** at fixed batch with position swaps; keep profiled runs and scored runs separate | a short-smoke +12 % vanished on swapped halves; a profiled run scored -6.6 % (sec. 11) |
| 10 | Keep an **append-only ledger** with explicit CORRECTION entries | several earlier claims were later corrected (sec. 5) |

---

## 1. Score anatomy (`handoff:workload-concurrency`, node score-anatomy)

| Item | Definition / value | Evidence |
|---|---|---|
| Score | tok/s/GPU = (sum input tokens **incl. cache hits** + sum output tokens) / (last request end - first request start) / (all prefill + decode GPUs). InferenceX `request_metrics.py` total_tput; identical to ours | code read (InferenceX `918524ff`) |
| Input share | C40 first baseline: 20,711.1 = input 20,561.9 + output 149.1; same-node e2g A2: input 21,957 of 22,114 | experiment |
| Prefix reuse | theoretical prefix hit of the AgentX trace 96.1-96.5 %; prefill serves mostly cached tokens (17.9M new vs 510.8M cached tokens/h on the 4+4 stack) | experiment |
| Identity | score ~ qps x mean ISL / n_GPUs. Check: x1.031 qps x 0.975 ISL = x1.005 predicted vs +0.42 % observed | experiment |
| Closed-loop model | lambda = C / (g + TTFT + D); g ~16 s idle gap per request (from lambda x e2e), D = OSL x TPOT. Calibrated C40 model 22.6k vs actual 22.1k; at C44 every +1 s TTFT ~ -2.5 % score | inference (2-run fit, verifier reproduced) |
| TTFT coupling | C44 vs C40: TTFT +3 s, qps only +0.4..+2 %, ISL -3.5 %; bigger prefill KV cut TTFT 12 -> 5-6 s and raised qps 1.22 -> 1.41 while TPOT stayed 11-15 ms | experiment (cross-run correlation) |
| ISL falls with C | closed loop: long cold requests complete less often inside the window; ppdc sweep mean ISL 130.3k (C56) -> 111.7k (C80), -14.3 %. Part of a higher-C gain is a lighter mix | experiment |
| Per-GPU identity (cross-stack) | per-GPU throughput ~ prefill-GPU fraction x req/s per prefill GPU x tokens/request; matched within 2 % on three stacks; prefill saturated at ~0.65-0.77 req/s per prefill GPU | second-hand, inference (uses API/PR data) |
| Headline conventions | an external 48.2K headline was the input-only column, another report the total; windows 3600 s (InferenceX) vs 1800 s in some runs | code read / reports |

Consequences:
- A change that only lowers TTFT raises the score in a closed loop (TTFT is in the loop period); a change that only
  lowers TPOT pays only if decode time is a material part of g + TTFT + D, or if decode KV / batch capacity binds.
- Always state window, client, token accounting (total vs input-only) and GPU denominator when quoting a number.

## 2. Workload characterization (`handoff:workload-concurrency`, node workload-characterization)

| Property | GLM-5.2 AgentX value | Measurement consequence |
|---|---|---|
| Dataset / client | `semianalysisai/cc-traces-weka-062126` (393 traces), scenario `inferencex-agentx-mvp`, aiperf 0.12.0, InferenceX `918524ff`; `--random-seed 42 --use-server-token-count` | pin the client commit and seed; record them per run |
| CONC meaning | number of trajectory lanes, not HTTP requests or running batch; sub-agent fan-out can exceed it (max 206 effective at C144, second-hand) | do not equate CONC with decode batch |
| ISL distribution | S2 run (4,240 requests): p50 72,380, p99 674,062, max 754,580; 29.0 % > 128K, 11.7 % > 256K, 3.3 % > 512K. Other runs: mean 116,963-141,801 | pull the real histogram before capping context (`--context-length 262144` would reject 11.7 %) or sizing per-request buffers |
| OSL | mean ~472-1,041 (p50 265-402); under simulated acceptance OSL describes the draft | output is ~1 % of the score |
| In-run drift | llr24 C96: ISL mean ~100-117k first 30 min vs 147-166k last 20 min; decode running (4 ranks) peaks ~66 at 20-40 min then falls to ~36 while KV usage stays 0.92-0.94; prefill PP0 batches/s 2.3 -> 1.45. llr7 5-min buckets: running 48.7 -> 54.2 -> 33.2, usage 0.86 -> 0.91 | whole-run averages hide the end-of-run capacity limit; use 10-min series (qseries / isl_series) |
| Window length | first 1800 s of a 3600 s run reads -6.2 % / -6.5 % (later turns are longer); p90 interactivity unchanged | compare equal windows only (second-hand) |
| Warm-up semantics | aiperf `_WARMUP_MAX_TOKENS = 1`: warm-up requests generate 1 token, so the decode shows no `Decode batch` lines for the warm-up (~13-19 min); first cache hits after ~10 min; prefill `/health` timeouts during warm-up with batches advancing = saturation, not a fault | do not alarm on an idle decode or on health timeouts in warm-up; decode gauges read 0 then |
| Warm-up cost | warm-up requests scale with CONC (10 per lane: 444 at C40, 707 at C64); at C64 on an overloaded config warm-up alone took 5,354 s | an exploding warm-up is an early overload signal: abort |
| Fast vs full mode | fast = 1200 s + 1 warm-up/lane (`AIPERF_EXPERIMENTAL_FAST=1`); full = 3600 s + 10/lane; a `DURATION=` on the bench command line wins over the config; DURATION >= 900 keeps `submission_valid` | never compare fast and full numbers |
| Warm-up windows | an unscored 30-min warm-up window read 24,958 vs 28,900 (-13.6 %) with equal req/s and mean input -14.3 % | normalize by qps and mean ISL before blaming the engine (second-hand) |
| Mix variance | mean ISL 116.4k -> 120.6k across llr3..llr7; 109.1k vs 116.0k (llr1/llr2); 3.5 % between a run and its replicate; earlier 141-149k (+-3 % of score by itself) | a delta inside the mix drift is not a result |

## 3. Run protocol: fresh vs warm, windows, flush (`handoff:warm-stack-protocol`)

Finding: on the v0.5.21 same-node series the first full AgentX run on a fresh stack (A1) scored 19,335-20,371 while a
second run on the same stack after `POST /flush_cache` on both legs (A2, caches cold again) scored 21,681-22,114
(+7.6 % .. +12.6 % per pair). The penalty was a decode-step slowdown of +7-12 % at matched load; `/flush_cache` did not
reset it, a restart did. Mechanism for our runs: **not established** (a kineto trace localized a ~8.5-10 ms/step GPU-idle
cross-stream gap on a fresh stack, but no warm trace was taken). A teammate measured one cause of a cold/warm drift on
their stack (decode draft reading uninitialized prompt KV when the prefill lacks the decode's EAGLE flags,
`handoff:prefill-mtp-seed`); that it is the same effect is inference. With that fix a fresh round matched a warm one
(34,582 vs 34,862, -0.8 %, second-hand).

The protocol trap it created: "v0.5.21 beats v0.5.19" (22,114 vs 21,032, +5.1 %) was a warm A2 compared with a fresh
run; fresh vs fresh it was -6.6 % (target config) / +0.1 % (relaxed config).

| A1 -> A2 pair series | Pairs with A2 > A1 | Range |
|---|---|---|
| Same-node stacks (7 series, 2026-10-10..21) | 27 of 29 | -3.6 % .. +13.4 % |
| Cross-node baseline (2026-10-21) | 1 of 3 | -2.5 % .. +2.0 % |

Protocol choices (in order of preference):

| Situation | Protocol | GLM-5.2 usage |
|---|---|---|
| A1 ~ A2 within noise (check once with a fresh A1, flush, A2, plus another fresh A1 on a restarted stack) | **fresh A1-only rounds**: bring up -> one 3600 s run -> stop; replicate only the best candidates (2-3 runs) | from 2026-10-22 (llr campaign); same-config fresh runs within +-0.1 % .. +-1 % |
| A1 << A2 and the cause cannot be removed yet | score A2 (warm) only, compare A2 with A2 at the same stack position; re-measure the final config fresh before quoting | 2026-10-11..21 same-node rounds |
| Extra concurrency points on a live stack (client-only knob) | allowed as A3/A4, labelled with stack position; not comparable with fresh A1 | q1's reference was an A3 while arms compared at A2 (a deviation) |
| Leaderboard (InferenceX AgentX) | the official runner redeploys per concurrency point, 10 warm-up/lane, no flush: it scores the cold state | re-measure the final stack under that protocol before quoting (second-hand check of preset equivalence) |

Flush mechanics: `POST /flush_cache` on the decode first, then the prefill; the prefill answers 400 while requests are
pending, retry every 10 s up to 60 times; confirm the next run's first `Prefill batch` lines show `#cached-token: 0`. A
60 x 400 loop usually means a bench is still running: check before relaunching.

Do NOT hide a cold penalty by pre-loading traffic or scoring warm only: the leaderboard runs cold. Record per run: n-th
run since restart, decode steps served before the window, window length, CONC, node.

Planning costs (GLM-5.2, for scheduling): one 3600 s AgentX bench ~77-101 min (warm-up 13-18 min + 60 min + ~4 min);
stack bring-up ~14-17 min; prefill HiCache 450 GB bring-up ~22 min; fresh round (bring-up + A1) ~1 h 50 min.

## 4. Noise floor and replicate policy (`handoff:measurement-discipline`, node noise-replicates)

| Comparison | Spread | Evidence |
|---|---|---|
| Best stack C104, 3 fresh runs (llr37/37r/37r2) | 48,713 / 48,103 / 47,795, +-1 %; qps +-0.1 % | experiment |
| C96 K3 stack, run + replicate (llr35/35r) | 47,843 / 47,950, +-0.1 % | experiment |
| C80 configs, 3 runs each (llr14, llr21) | +-0.8 % / +-0.9 %; pairwise up to 1.6 % | experiment |
| Same-node v0.5.21, warm A2 | 21,681-22,114 (~2 %, -0.8 .. +1.2 % around mean 21,853) | experiment |
| Same-node v0.5.21, fresh A1 | 19,335-20,371 (~5 %) | experiment |
| Same-node baseline on 3 nodes | 21,814 / 21,538 / 20,516, mean 21,289 (-3.6 .. +2.5 %) | experiment |
| Node-to-node, identical argv (token diff = node/IP only) | 21,766 vs 19,746 / 19,650: -9.3 %, cause unknown | experiment |
| Teammate, same config on two nodes | 33,098 vs 31,931: -3.5 % (an earlier "+3.7 % faster node" came from a cross-day, cross-image comparison and had the wrong sign) | second-hand |
| Kernel A/B in the e2e harness | ~3 % run-to-run / node-to-node | experiment |
| Garble-free stack at C104 near its saturation | 42,186 vs 37,919 (-10 %) between run and replicate | experiment |

Policy:
- Measure the band with 2-3 unchanged replicates of the current base **on the same nodes**, at the operating point
  (spread grows near saturation).
- Treat < ~1-2 % as unresolved (llr13 +0.9 % and llr14 +0.35 % were declared inside noise; < 0.5 % = neutral on the
  best stack). Opposite-sign single replicates (+2.4 % / -1.3 %; +1.7 % / -2.3 %) mean "no consistent effect".
- Avoid comparing single runs across nodes; if forced onto another node, run the reference there too or label the
  delta node-confounded (cross-node deltas < ~10 % were not evidence).
- Use single runs to steer, replicates to confirm the final best (A1-only rounds + replicate the best).
- qps is tighter than the score (+-0.1 % vs +-1 % at C104); a consistent secondary signal (e.g. non-overlapping TTFT
  p90 across replicates) can support a small gain. Example: llr51 (decode mem 0.96) scored +1.2 % with qps flat and ISL
  +1.5 %: unreplicated, at the edge of the band, not adopted as a result.

## 5. One-variable discipline (`handoff:measurement-discipline`, node one-variable-discipline)

| Practice | How | Evidence |
|---|---|---|
| Named reference | every run states its parent run and its single change | all campaign briefs |
| Layered config | one small `site.env` per run that sources its parent and changes one thing; extra args are appended after kit defaults so they win (`--mem-fraction-static`, spec flags); patched files mounted read-only over the image; kit / overlay md5 files freeze provenance | experiment / code read (incl. teammate's layering) |
| Dryrun + token diff | render the full docker/engine argv + env without starting anything; token-diff against the proven run's **rendered/live** command; only intended deltas may differ | experiment |
| Diff the live command, not the README | a recipe's `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512` sat in an env variable that the launcher never read; the "proven" run's log had 0 matches | experiment |
| Same argv != same experiment | different node, image build ID, cache location (node-local vs network FS), date or a foreign container make it node-confounded | experiment |
| Multi-variable pairs are not sweeps | C32 -> C40 changed concurrency, HiCache, graph/max-running bs 64 -> 128, a JIT kernel, a workaround removal, warm-up 1 -> 10/lane and duration 1200 -> 3600 s; the 20,711 vs 12,448 gap is not attributable | experiment |
| Header hygiene | boilerplate in the site-file header ("C80 3600 s") went stale while CONC was 96/104; keep only parent + change in the header | code read |
| Queue races / inherited assignments | a plain (non-default) assignment inherited from a parent file, or a run queue picking an edited file, breaks the single-variable claim | `handoff:measurement-discipline` |
| Append-only ledger | one row per run / optimization (tried / not tried / todo, run id, result); explicit CORRECTION entries instead of silent edits (corrected: a shim's wall/span 1.46 -> 1.00, "tokenizer workers drop decode logs" = warm-up phase, router feature ownership, decode KV token count 8,869,120 not ~9.8 M) | experiment |

Ledger: `handoff:campaign-process` (node idea-ranking-ledger). Harness hooks for the hatches above:
`handoff:tools` (node run-automation).

## 6. Live config verification (`handoff:measurement-discipline`, node live-config-verification)

Verify at every layer the knob passes through, before a long run:

| Layer | What to read | Note |
|---|---|---|
| Engine CLI args | `/get_server_info` (or `/server_info`) and the `server_args` startup line, both legs | holds CLI args only, not env vars |
| Container env | `docker inspect` env / the emitted `docker run` line | a Cmd-only snapshot cannot prove env state |
| Router | the router's startup `Config` line (e.g. `decode_input_demand`, session affinity, guard release) | env names drift between router builds |
| Runtime patches / overlays | a positive per-rank `patched X` / `active on N layers` log line | absence = the run measured nothing |
| Graph replay | execution counts / eager-collective lines (sec. 11) | not the flag you passed |
| Benchmark metadata | recompute the GPU denominator from the actual layout (sec. 9) | metadata fields lie |

No-ops actually found (each cost a run or a bisect round):

| Knob | Why it did nothing | Detected by |
|---|---|---|
| fused-indexer overlay env (llr22) | the overlay targeted a module path the image did not have (renamed upstream); 0 `fused_indexer rows` lines; llr22 became a replicate | grep of the startup log; fixed by a path alias (llr42) |
| a top-k force-path env | the sglang in the image never called that aiter function | code grep |
| two Mooncake "disable HIP transport/dmabuf" envs | read nowhere in the image | code grep |
| peer-kit numerics envs (3 of 4) | one defaulted to the same value (`EnvBool(False)`, unset == 0), one was set True when unset, one name absent from the image; only `--disable-custom-all-reduce` changed behaviour | code read of our image |
| `MC_ENABLE_DEST_DEVICE_AFFINITY=0` | presence-only `getenv`: =0 still enables; unset to disable (second-hand code read) | code read |
| router R2 env name | the older env name occurs 0 times in one router binary, the new name once (would be ignored there; inference, not run) | binary strings + startup Config line |
| model config default | a feature already on by default in `config.json` (index_share_for_mtp_iteration) | `handoff:model-intake` |
| bench GPU split | `PREFILL_TP=1` metadata made the score divide by 5 instead of 8 under PP4 | `gpuchk` check |

A config-audit pass on both legs (argv + live server_info: backends, overrides, HiCache on prefill only, MTP args,
TP/DP/DPA, ports, caches) gave 9 pass + 1 "pass with limit" before a 2.5 h run. Label which checks are inference.

## 7. Judge a change beyond the score (`handoff:measurement-discipline`, node judge-beyond-score)

Per-run summary row (produced by `llsum` in `handoff:analysis-toolkit`): score, qps, mean ISL, TTFT p50/p90, TPOT,
KV transfer p50/p90, prefill queue time, decode transferred time, GPU / CPU prefix hit, error count, count of 1800 s
`KVPoll.WaitingForInput` timeouts (`handoff:kv-transfer`, node transfer-timeouts).

| Check | Example where it changed the verdict |
|---|---|
| qps + ISL, not score | llr2 (decode mem 0.95): 35,997 vs 37,392 (-3.7 %) but qps 2.619 vs 2.557 (+2.4 %), ISL -6.0 %, TTFT p90 6.51 vs 10.14 s, decode KV 3.19 M vs 3.00 M tokens/rank: a shorter mix, not slower serving (`handoff:decode-mem-fraction`) |
| Prefix-hit parity | a same- vs cross-node comparison was accepted only because server GPU hit was within 0.3 points (94.22 vs 93.91 %); an earlier comparison in the project (0.52x) was a cache-hit artefact. llr40 moved prefill hit 0.43 -> 0.33, unexplained |
| Quantiles per stage, not means | teammate's Triton DSA backend: TTFT p50 -24.18 %, p90 -32.25 %, ITL p90 flat; another change improved ITL p50 but worsened TTFT p90 +2.13 % (second-hand) |
| Output + completions next to total | output tok/s +3.06 % with completions +0.13 % and output length +2.93 %: token throughput is not request capacity (second-hand) |
| Matched request pairs | pair requests across runs by conversation / turn / trace ids; inputs differ by a few tokens (a random cache-bust id is injected into the first-turn prefix); fix the tolerance (<= 8 tokens and <= 0.1 %, identical output length) before seeing results (second-hand) |
| Matched-load step time | cross-node TPOT 15.7 vs 12.2-12.7 ms same-node looked like a slower decode; binned by the **busiest** DP rank's running requests the per-step cost was identical (pooled curve predicts within +0.08..+0.15 ms): cross-node just decodes more requests at once (4-DP running 23.5 vs 15.0-16.5). Binning by total running invents a 1.6-2.0 ms residual (`handoff:bottleneck-localization`, node matched-load-step-time) |
| Decode step p50 as attribution metric | 55.3 (llr24) -> 44.6 (K3) -> 43.3 (FP8 draft) -> 42.1 ms (GEMM csv): changes that did not move step p50 were neutral e2e; ones that raised it (43.0, 43.1) lost |
| Decode output rate for layouts | compare decode layouts by running x accept / step (DPA4 ~1.25 tok/ms vs DCP4 ~1.11-1.14 tok/ms on the same 4 GPUs, C40; `handoff:decode-dpa-vs-dcp`), not TPOT or running count, which move with the bottleneck |
| Stage histograms for transfer claims | same- vs cross-node claims checked with transfer-stage histograms (`handoff:shape-same-vs-cross-node`) |

Saturation reading order (from the P8D8 sweep analysis): (1) tok/s/chip, output throughput, profiled-request count;
(2) TTFT p50/p90 and errors; (3) effective prefill / decode concurrency; (4) aggregate vs per-user decode throughput;
(5) theoretical vs actual cache hit and cache usage; (6) ITL last, labelled "conditioned on reaching generation".

## 8. Concurrency sweeps as measurements (`handoff:concurrency-sweep`)

| Rule | Evidence |
|---|---|
| Sweep from below the expected knee and bracket the peak; a sweep whose lowest point is its best has not found the maximum | P4D4 v0.5.19: C40 19,799 / C56 14,676 / C72 8,764 / C96 3,028; P8D8: C80 19,513 / C112 19,014 / C144 12,555 |
| Past the peak the drop is a cliff, not a plateau | K3 stack: C104 48,204 (mean of 3), C108 47,322, C112 45,668 (-6.3 % vs llr37) |
| Re-sweep after a structural win, a large capacity / step-time change and after removing an unsafe flag | garble-free settings peaked at <= C88 (44,245) instead of C104 |
| Per point record score, qps, ISL, TTFT p50/p90, TPOT, errors, timeouts, decode KV usage, prealloc-wait fraction, prefill batches/s, prefix hit | `handoff:concurrency-sweep` |
| Decode prealloc-wait fraction (share of decode log lines with `#prealloc-req > 0`) marks the peak: K3 stack C96 0.35, C104 0.58, C108 0.73, C112 0.90; an earlier config C80 0.11, C88 0.35, C96 0.59; throughput peaked at ~0.5-0.6 | experiment (empirical correlation), this stack family only |
| One deployment per point is cleaner; a sweep on one live stack carries cache history and stack position | `handoff:warm-stack-protocol` |

Saturation signatures (node saturation-signatures): ITL/TPOT **improve** past the knee (P4D4 ITL 13.58 -> 11.08 ms
while throughput fell to 15 %; C144: TTFT p90 227 s with ITL p50 13 ms, second-hand) because survivors decode in small
batches; TTFT p50 can fall at a worse point because fewer, shorter requests complete (C96 44.67 s vs C72 85.21 s with
808 vs 1,996 profiled; quote mean + p90 + completion count); failures skew to long ISL (C256 failed mean ISL 396,554 vs
83,649 success); actual prefix hit collapses vs theoretical (82.96 % vs ~95.5 % at C144, second-hand). Never read ITL
as a capacity signal. At an overloaded point first rule out caps, graph coverage, rank imbalance and NIC, then study
the first step past the peak rather than the saturated point (second-hand).

## 9. Metric and gauge semantics traps (`handoff:measurement-discipline`, node metric-semantics)

| Metric | Trap | Use instead |
|---|---|---|
| `sglang:pending_prealloc_token_usage` | declared and exported but never assigned in srt: always 0 | decode-log `pre-allocated usage`, or kv_used_tokens - decode_sum_seq_lens (code read) |
| decode `/metrics` pool gauges (`decode_sum_seq_lens`, `kv_used_tokens`) | refresh only when decode batches run: 0 during warm-up; in one sweep every decode series had std 0 over 46,322 scrapes while logs showed 1.4-4.9 running | `Decode batch` log lines; check std/min/max of a gauge once per stack |
| KV usage ~100 % | resident = used (non-evictable) + evictable; prefill non-evictable 7.44 % while resident 99.87 %, ~2.99 M reclaimable tokens with queue > 0 (second-hand, SGLang 0.5.19) | split active / evictable / free per rank and check the capacity identity |
| `sglang:is_cuda_graph` | instantaneous gauge read ~0 while monotonic counters showed 121,099 graph passes and 0 eager (second-hand) | mode-labelled monotonic counters |
| server prefix-hit counters after an upgrade | v0.5.22 log showed 48.1 % hit while API `cached_tokens` showed 96.3 % (same as v0.5.21) and throughput matched; with write_back client GPU + host hit can exceed 100 % (second-hand) | API-level `cached_tokens`, cross-checked with engine logs |
| bench `gpu_hit` field | 0.373 vs 0.494 between runs while the prefill log hit stayed 0.965; cause unknown | engine log counters |
| per-GPU score under PP / DCP | harness derived GPU count from TP: PP4 x TP1 prefill counted 1 GPU (score / 5, not / 8); `decode_dcp_size` reads 1 for DCP4 runs; result JSON mislabels topology; mixed (aggregated) runs divide by 4, PD by 8 | recompute from total tok/s and the real GPU count; compare totals across layouts |
| `spec_accept_length` vs `spec_accept_rate` | length = accepted drafts + bonus per forward; rate = accepted / proposed; a broken config read length 1.25 / rate 0.05 | name the metric and its definition |
| `spec_accept_length` gauge | recent-mean gauge; an idle rank keeps its last value or reads 0; under simulation it reports the forced value | read only ranks whose `spec_verify_calls_total` moved, under load (`handoff:acceptance-measurement`) |
| KV transfer latency / inflight | latency includes the polling wait after the last chunk (code read); at C80 it sat at ~1.5 s independent of transfer size (that PP consensus causes it is inference); "inflight" = last-chunk send -> Success poll, incl. poll lag (code read); Mooncake never sets the transfer-time field, so the reported GB/s is a ratio, not a bandwidth; decode transfer wait includes prefill queue + compute; never derive bandwidth from waits | `handoff:kv-transfer` (node transfer-metric-semantics) |
| ITL / TPOT / interactivity | improves under saturation (sec. 8); TPOT also rises when upstream gets faster (more running) | matched-load step time (sec. 7) |
| benchmark "modes" and windows | fast vs full, 1800 s vs 3600 s (sec. 2) | same mode and window on both arms |

Rule: before trusting a metric, grep that something writes it, and cross-check it against log lines once per stack.

## 10. Speculative acceptance in measurements (`handoff:acceptance-measurement`)

- `SGLANG_SIMULATE_ACC_LEN` forces the accept **count** (first N positions, unverified draft tokens written to the
  output): it holds MTP constant so a sweep measures one other variable, but the acceptance gauge then carries no
  information and OSL describes the draft. Input-side throughput and TTFT are unaffected (code read).
- Real acceptance is input-driven: 2.506 (freeform) to 4.456 (memorized) on one unchanged deployment (1.78x). Real
  AgentX served PD: mean 2.57-2.59 (taken with the prefill lacking the EAGLE args: not a clean measure,
  `handoff:acceptance-measurement`); offline AgentX-style synthetic prompts K5 2.67-2.81 / K3 2.32-2.61; real coding prompts K5
  3.81-3.92 / K3 3.12-3.24, vs simulated 3.61 (K5) / 2.99 (K3). The benchmark's filler text depresses acceptance.
- Prove real acceptance by the variable's absence from the emitted launch line (0 occurrences), and run the
  correctness gates before switching to simulated perf runs (`handoff:correctness-gates`).
- Label every simulated number; report the garble-free envelope separately (`handoff:tuning-flow`).

## 11. Kernel A/B and profiling under graphs (`handoff:kernels`, nodes kernel-ab-protocol, kernel-profiling-graphs)

The kernel-level method in depth (decode bench tools, graph-mode attribution, ROCm profiler visibility, operator
worksets, KernelForge, overlay integration) is in `references/kernel-profiling-and-optimization.md`; the rows below are
the measurement rules it relies on.

### Kernel A/B protocol

| Step | Detail | Evidence |
|---|---|---|
| Bound it first | estimate the upper bound from the kernel's profile share: a routing-kernel switch whose kernel was not in the top 12 (< 2 %) cannot clear ~3 % noise; evaluate at kernel level instead of an hour-long run | code read + profile (second-hand) |
| Mount, do not rebuild | changed files in a decode-only mount list (`<src>\t<dst in container>`), one variable vs the reference env, dryrun + token diff, A1 only | experiment |
| Read three numbers at the same CONC | TPOT, decode step time from `Decode batch` lines (step p50), score; e2e spread ~3 % | experiment |
| Fixed-batch engine-internal bench | drive the model worker + EAGLE worker directly (real weights / routing / graphs, synthetic KV prefix, simulated acceptance), median step at running == N, ~6 min per point; two pairs with GPU halves swapped | `handoff:tools` (node decode-bench-tools) |
| Short smokes are not scores | 300-600 s smoke "+12 %" (19,542 vs 17,409) vanished on swapped halves (16,914 vs 16,960); a smoke "custom AR ON -18 %" was noise and the decode bench showed AR ON faster | experiment |
| Profile alone on the node | an eager profile taken while another TP4 job ran showed RCCL all-gather 45.3 % + reduce-scatter 24.2 % of verify (62,159.6 us vs 4,386.1 us alone); fixed-cost kernels also moved; collective time absorbs every rank's skew | experiment |
| Op speedup != e2e gain | a fused indexer with a 1.36-1.40x op speedup, once engaged on rows 4..48 (warm-up CHECK identical slot sets 48/48, rows=48 only), gave -1.5 % e2e; per-M bmm configs faster in microbench were neutral e2e (`handoff:kf-decode-overlay`, node fused-indexer; `handoff:kernels`) | experiment |
| Correctness separately | simulated acceptance waives it: a kernel change needs its own check | experiment |

### Profiling under CUDA/HIP graphs

| Rule | Evidence |
|---|---|
| Rank time in the deployment's graph mode; take shapes (op, grid, input dims) from an eager twin at the same bs; join the two tables, split by spec phase (verify / draft / draft-extend) via host annotations | experiment (profiling rules, kernel-table generator) |
| Sort by device-kernel self time only (record_function spans appear as overlapping rows); category names differ by graph mode | experiment |
| Verify graph replay by execution counts, not by the flag: a bench exited 0 with graph executions {0, 0, 0} because a renamed eligibility flag was set under its old name; fixed run showed 30/30/30 | experiment |
| Detect silent eager fallback by counting eager NCCL collective lines after "server is fired up": ~17.8k per rank with index_share on vs 0 off | experiment |
| Graph-replayed verify can be unprofilable: torch profiler 0 kernel records inside the verify graph (DPA4 decode, llr7r); in a DCP4 decode kineto trace only 1 of 20 verify launches carried its kernels (so a "13 % busy" whole-trace figure was an artifact); `--disable-decode-cuda-graph` crashed at start-up; `rocprofv3 --attach` reported success and wrote nothing. A teammate made the live verify graph visible (1,937 kernels per step, 40/40 steps) with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` set before process start, collection-only, perturbation not A/B'd (second-hand; `references/kernel-profiling-and-optimization.md` section 2.4, `handoff:profile-e2e-live-server`). Count kernels per graph launch and establish a working path (capture-time profiling, the packet-capture switch, a known-good eager mode) at model bring-up | experiment; teammate result second-hand |
| ROCm traces can carry fake late end timestamps (a 64 KB HtoD "200 ms", a 5 us kernel "450-780 ms" overlapping later kernels on the same stream); clip to the next op on the stream, use per-kernel medians; earlier stall conclusions were withdrawn | second-hand |
| A profiled run is not a score: llr7r scored 38,935 vs 41,679 (-6.6 %); trace save stalled PP stages ~45-49 s each (whole pipeline); ~82 % of the gap attributed to the profiling window (inference). Quote TPOT only from non-profiled runs | experiment |
| A killed `docker exec` leaves the in-container profiler process running | experiment |

## 12. Per-run checklist

A reminder list, not a gate. Items 1, 4 and 8 caught the costly GLM-5.2 mistakes (multi-variable pairs, no-op knobs,
deltas read inside the noise); the rest are cheap habits. Skip what does not apply to the run at hand, and fold the
record into one ledger row rather than separate documents.

Before launch:
1. Site file names parent + one change; dryrun rendered; token diff vs the parent's rendered command shows only it.
2. Node preflight (idle GPUs, disk, foreign containers, rails): `handoff:node-preflight`.
3. Protocol fixed and written: fresh A1 / warm A2, window 3600 s, warm-up 10/lane, CONC, seed, client commit.

After bring-up, before the window:
4. Live audit: server_info both legs, docker env, router Config line, per-rank `patched` lines, graph capture lines.
5. No eager-collective lines after start-up (graph fallback).

After the run:
6. Summary row: score, qps, ISL mean, TTFT p50/p90, TPOT, hits, transfer p50/p90, errors, 1800 s timeouts; steady-window
   per-rank decode / prefill stats (`bneck`), 10-min series (`qseries`, `isl_series`): `handoff:analysis-toolkit`.
7. Recompute the per-GPU denominator from the real layout.
8. Compare against the reference: inside the noise band -> "unresolved", replicate if it is a candidate best;
   cross-node / cross-image -> label confounded.
9. Ledger row (and a CORRECTION row if an earlier claim changes).

## Sources (handoff ids)

`measurement-discipline`, `warm-stack-protocol`, `workload-concurrency`, `concurrency-sweep`, `analysis-toolkit`,
`acceptance-measurement`, `bottleneck-localization`, `kernels`, `tools`, `kv-transfer`, `prefill-mtp-seed`,
`sim-acceptance-waiver`, `correctness-gates`, `best-stack-garble`, `decode-mem-fraction`, `shape-same-vs-cross-node`,
`model-intake`, `node-preflight`, `campaign-process`, `tuning-flow`, `decode-dpa-vs-dcp`. `workload-concurrency`, `kernels`,
`tools` and `kv-transfer` are parent handoffs; their child nodes named above (score-anatomy, kernel-ab-protocol, ...)
have no handoff of their own and are written inline in those parents. Kernel-level examples cited here
(`profile-e2e-live-server`) are kbk handoffs, published as `kbk-<id>`. Raw evidence: research atoms G01-G18, X1-X6
(ids in the private trace of this file).
