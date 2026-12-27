# Workload and concurrency (closed-loop AgentX)

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the overview of the workload side of PD-AgentX tuning. Before any engine lever, it pays to know (1) what the score actually counts, (2) what the agentic workload looks like and how it drifts, and (3) at which client concurrency to measure. This branch holds one child handoff (`concurrency-sweep`) and two method sub-items written inline below (`score-anatomy`, `workload-characterization`).

Where it applies: any PD-disaggregated (prefill leg -> KV transfer -> decode leg) deployment benchmarked with a **closed-loop, multi-turn, long-context agentic replay** (here: InferenceX AgentX, scenario `inferencex-agentx-mvp`, public trace set `semianalysisai/cc-traces-weka-062126`, 393 traces, driven by AIPerf). Each of the CONC lanes replays a session: it waits for its previous turn to finish (plus an idle gap) before sending the next one, so the request rate is an output of the system, not an input.

Transferability: **[agnostic]**. The rules transfer to any model; the numbers (ISL, OSL, peak CONC) are GLM-5.2 on MI355X with this trace set and must be re-measured.

Takeaway for a new model: 1. The score is ~99 % input tokens (cache hits included): tok/s/chip ~ qps x mean ISL. Any delta must be split into a rate part (qps) and a mix part (mean ISL); a "gain" that is only a lighter mix is not more capacity. 2. In the closed loop, lambda = CONC / (idle gap + TTFT + decode time). TTFT inflation lowers qps directly. On the v0.5.21 same-node runs TTFT was the term that moved (5-12 s) while TPOT stayed ~11-15 ms, so qps tracked TTFT there (cross-run correlation, not a controlled split); a teammate's 2P1D comparison (second-hand) shows the opposite trade is possible, so read the full lane cycle, not one latency. 3. The workload is long and heavy-tailed (ISL p50 72k-110k, p99 674k, max 755k) and drifts within one hour (ISL ~100-117k early -> 147-166k late), so the end of the run sets the capacity limit, not the average. The mix differs > 3 % run to run; warm-up requests are `max_tokens=1`. 4. Concurrency is the first-class knob and its peak moves after every capacity or step-time change (C40 -> C56 -> C72-C80 -> C96 -> C104 on GLM-5.2): re-sweep, bracket the peak, replicate (child `concurrency-sweep`).

## Source and conditions

Original recorded handoff: `workload-concurrency`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| C40 score composition | input 20,561.9 + output 149.1 = 20,711.1 | - |
| X1 C44 vs e2j R2 C40 decomposition | +0.42 % score | e2j R2 |
| llr2 (decode mem 0.95) vs llr1 | 35,997 | llr1 37,392 |
| closed-loop model C40 | 22.6k (model) | actual 22.1k |
| ppdc mean ISL C56 -> C80 | 111,655 | 130,322 |
| llr24 C96 in-run ISL drift | 166,027 (50-60 min) | 104,941 (0-10 min) |

## Procedure

Decision guide (a suggested order on a new model, not a checklist to complete; commands in `items/command`). Skip
steps your evidence already answers; the checks in this kit are a minimum bar, and polishing trivia (extra columns,
re-deriving numbers you already have) is a waste of tokens and GPU hours.

Step 0 (before the costly steps 5-6, each CONC point is a 1 h+ run plus warm-up): do the cheap analysis in
`## Open directions` - read the scorer and replay code, check how published references define their headline, read
the qps / mean ISL / TTFT / time-bucketed decode and prefill counters of the runs you already have, and plug them into
the closed-loop model. Run a new CONC point only when it can discriminate named hypotheses (e.g. "the peak moved up"
vs "the gain is a lighter mix").

| Order | When | Part | What to do | Measured effect on GLM-5.2 |
|---|---|---|---|---|
| 1 | once, before tuning | `score-anatomy` | read the scorer code: which tokens count (cache hits?), which GPUs divide; recompute per-chip from total tok/s and the real P+D GPU count | input 20,561.9 of 20,711.1 tok/s/chip at C40 (99.3 %); per-chip = total / 8 GPUs (P4 + D4) |
| 2 | once, then per shape | `workload-characterization` | pull ISL/OSL histograms from a profiled run; time-bucket ISL, decode running, KV usage, prefill batch rate over the hour | ISL p50 72,380 / p99 674,062 (C80); ISL mean 104,941 (0-10 min) -> 166,027 (50-60 min) in one C96 run |
| 3 | every run, after the bench | `score-anatomy` | decompose the score delta into qps and mean ISL; read TTFT next to them | X1 +0.42 % = qps +3.1 % x ISL -2.5 %; llr2 score -3.7 % with qps +2.4 % (ISL -6.0 %) |
| 4 | after the first stable stack | `score-anatomy` (closed-loop model) | fit lambda = C/(g + TTFT + D) on 1-2 runs; read how many seconds of TTFT a CONC step can afford | model C40 22.6k vs actual 22.1k; at C44 each 1 s TTFT ~2.5 % of score (inference) |
| 6 | every run | `workload-characterization` (warm-up) | do not judge liveness or capacity from the warm-up phase (max_tokens=1, cold cache); arm watchdogs only after profiling starts | warm-up C40 ~18 min; C64 overload: warm-up alone 5,354 s |

Knobs (client side; exact names as used):

| Knob | Value on GLM-5.2 | Note |
|---|---|---|
| `--concurrency` (`CONC`) | 32 ... 256; best stacks 88-104 | number of trajectory lanes, not running batch |
| `--benchmark-duration` (`DURATION` / `AGENTX_DURATION`) | 3600 (full); 1200 (fast) | `DURATION>=900` keeps the submission valid |
| `--warmup-requests-per-lane` (`AGENTX_WARMUP_REQUESTS_PER_LANE`) | 10 (full); 1 (fast) | warm-up records are dropped (444 at C40) |
| `--trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75` | as run | where in each trace a lane starts |
| `--warmup-grace-period 1800`, `--random-seed 42`, `--failed-request-threshold 0.10`, `--use-server-token-count`, `--num-dataset-entries 393` | as run | ISL counts cache-hit tokens (metric code read); the exact effect of `--use-server-token-count` was not code-read here |
| `AIPERF_EXPERIMENTAL_FAST=1` | not used | only sets duration 1200 + warm-up 1/lane (code read); config files set both explicitly |

Decision rule for the branch (guidance; the GLM-5.2 bands are priors): keep a change if its gain survives the qps x
ISL decomposition (qps up, or ISL-normalized rate up) and exceeds the replicate spread (+-1 % on the best stack);
re-find the CONC peak after a kept change. Comparing runs at different CONC, window length or warm-up protocol gives a
confounded delta (a measurement-correctness hazard), so match them. If two or three consecutive one-knob changes or CONC
steps land inside the noise band, step back: re-diagnose the binding stage and look at the structural options in
`## Open directions`, and keep some budget for exploratory runs.

## Applicability

Measured with GLM-5.2-MXFP4 (fp8_e4m3 KV) on 8-GPU MI355X nodes served PD-disaggregated by SGLang (0.5.19-, 0.5.21- and 0.5.22-based ROCm images) with Mooncake KV transfer, same-node and cross-node 1P1D layouts, driven by the InferenceX AgentX closed-loop replay (InferenceX 918524ff, AIPerf 0.12.0, trace set `semianalysisai/cc-traces-weka-062126`, 393 traces, seed 42, 3600 s full mode), 2026-09-18 to 10-28. Every throughput number used simulated MTP acceptance except one real-acceptance C40 run. The rules transfer to closed-loop agentic replays on any model; ISL, OSL, the CONC peak and the noise band must be re-measured, and the ~99 % input share assumes long ISL, short OSL and high prefix reuse.

## Watch out

1. Throughput here is timing only: every number used simulated MTP acceptance and the campaign's best stack garbles with real acceptance. OSL measured under simulation describes the simulated draft, not the model's real outputs.
2. The score is ~99 % input tokens (cache hits included), so a delta can be pure mix: one change lowered the score while raising qps because mean ISL fell. Report qps, mean ISL, TTFT p50/p90 and TPOT with every score.
3. Mean ISL falls as concurrency rises and differs by several percent between runs of the same config, so part of a higher-CONC score is a lighter mix; treat score deltas below ~1-2 % as noise without replicates.
4. Whole-run averages hide the late-run limit: contexts grow through the hour (ISL mean ~105k in the first 10 min, ~166k in the last 10 min at C96), so bucket queue and capacity counters by time.
5. Warm-up is not the scored workload. Warm-up requests are `max_tokens=1` on a cold prefix cache, so missing decode batch lines, prefill `/health` timeouts and `returned=0/N` for minutes are normal (a liveness guard armed during warm-up killed a run); warm-up speed did not track the score, first-wave extrapolation was badly wrong, and a warm-up lasting well over an hour (one overloaded C64 run) is a sign to abort and lower CONC.
6. Per-chip throughput divides by all prefill and decode GPUs (one kit's JSON metadata divided by 5 instead of 8), and published headlines may be input-only columns or 1800 s windows; check how a reference defines its number before comparing.
7. Do not cap `--context-length` without the ISL histogram: the AgentX ISL tail runs far past 262144 tokens, so that cap rejects part of the workload.
8. The closed-loop model (lambda = C / (gap + TTFT + decode)) was fitted on two runs; use it to rank directions, not as a result.
