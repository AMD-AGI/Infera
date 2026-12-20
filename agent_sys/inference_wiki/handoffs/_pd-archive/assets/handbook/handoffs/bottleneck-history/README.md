# How the binding stage moved during the campaign

Completed diagnostic/reproduction procedure and selected observed outputs.

**What this is.** A case history. For each phase it gives the evidence that identified the stage and the change that moved the limit somewhere else. It is the worked example for the method in the parent handoff `bottleneck-localization` (queue states, Little's law, busy fractions). It is not a lever.

**Bottleneck / architecture it applies to.** Any prefill/decode-disaggregated deployment serving a closed-loop, multi-turn, long-context agentic workload. In such a workload every turn re-sends the whole context and the prefix cache does most of the prefill work. Transferability: **[agnostic]** for the pattern: the limit moves, it moves upstream when decode gets faster, and you re-diagnose after every structural win. **[specific]** for the stage order and every number below (GLM-5.2-MXFP4, MI355X, SGLang v0.5.19/0.5.21/0.5.22-based images, Mooncake, MTP with simulated acceptance).

**Takeaway for a new model.** Do not carry over "the bottleneck" from one shape or concurrency to the next. On GLM-5.2 the limiting stage was read at seven successive points (P1-P7), and it changed between consecutive points:

## Source and conditions

Original recorded handoff: `bottleneck-history`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| P0 teammate P8D8 C80 | P queue mean 5.576 s | D allocation mean 0.034 s |
| P1 same-node C40 | decode busy 0.93-0.96 per DP |  |
| P2 same-node C40 -> C44 | KV send residence 5.25 s | 2.95 s at C40 |
| P3 x8p (prefill 8 experts, prefill KV +50.8 %) | 25905 | q1 22,306 |
| P4 same-node G2 C64 | inflight 23.0 s | pf90 C48 inflight 5.7 s |
| P5 ppdc1 (PP4 prefill, DCP4 decode) C56 | 27426 | g3x1 (TP4/DPA prefill) 25,524 |
| P6 llr7 vs llr3 C80 | 41679 | llr3 37,743 |
| P6 llr24 C96 | 44432 | llr21r C80 mean of 3 43,399 |
| P7 HC500 + E1 (teammate) C104 | 50574 | v3 base 48,360 |

## Procedure

This is a method replay, not a knob. Apply it at every phase of a new-model campaign. The commands are in
`items/command` (log greps, `bneck`-style per-rank stats, Little's-law residence from /metrics, stage histograms).

**Signals to read, per leg, at the operating concurrency (steady window, warm-up excluded):**

| signal | where (SGLang names) | what it says |
|---|---|---|
| decode busy fraction / GPU use | decode log step times vs wall; `rocm-smi` 1-s probe | ~0.93-1.0 = decode is the service bottleneck |
| decode step ms vs busiest-rank running | `Decode batch` lines (one per 40 steps per DP rank) | matched-load step cost; separates slower steps from more load |
| decode `#prealloc-req` frac>0, `token usage` | `Decode batch` lines | decode KV capacity binds when prealloc-wait is high and usage is ~0.9+ |
| decode `#transfer-req` | `Decode batch` lines | requests whose KV is still arriving |
| prefill `#queue-req`, `#pending-token`, share of bins with a queue | `Prefill batch` lines (PP0 for a PP prefill) | prefill service binds when its queue is non-empty most of the time |
| prefill `#bootstrap-req` | `Prefill batch` lines | prefill waiting for the decode to allocate (decode backpressure) |
| prefill `#inflight-req` and residence | `Prefill batch` lines; `num_prefill_inflight_queue_reqs` gauge | KV send in flight (last chunk sent -> transfer Success) |
| stage latency histograms | /metrics `per_stage_req_latency_seconds{stage=prefill_transfer_kv_cache}`, `queue_time_seconds`, `kv_transfer_total_mb`, decode `kv_transfer_alloc` | per-request stage time; transfer bytes per request |
| Little's-law residence | mean(sum over DP ranks of a gauge) / lambda, lambda = profiled ok requests / duration | splits TTFT into queue / forward / KV send; validate: #running/lambda == e2e - TTFT within ~0.2 s |

**Procedure (suggested order; adapt it, the point is the diagnosis, not the checklist).**

0. Before a costly run, do the cheap analysis in `## Open directions` (read the scheduler / transfer code path for
   the suspected stage, search upstream issues/PRs, read the logs and /metrics you already have). Run the GPU
   experiment only when it can tell named hypotheses apart (for example "decode step-bound" vs "prefill queue-bound").
1. Run the real workload at the operating concurrency. Use the full scored duration (3600 s here); take the steady
   window (here: skip 10 min, drop the last 3 min).
2. For each leg compute the signals above. The leg whose queue is non-empty most of the time, or whose GPU is busy
   about 95-100 % while the other has slack, is the candidate.
3. Confirm with a **one-leg capacity or speed probe** before you optimize. Enlarge or speed up one leg only, and add
   a control that changes the same code path without the capacity. Example: P3, expert reduction with a KV-capped
   control.
4. Apply the lever for that leg. **Re-run step 2 after every structural win.** In a closed loop the queue usually
   moves to the adjacent stage (P6: llr3 -> llr7).
5. Re-run step 2 at each new concurrency. The binding stage changed between C40, C44 and C48 on the same stack.

**Decision guidance.** Most GPU time pays off on the knobs of the leg that is queued at the operating point. If a
lever for a non-binding leg (for example TTFT or transfer while decode is saturated) shows no score change, record it
as "non-binding at this point" rather than "rejected forever", and re-test it after the limit moves. If about three
consecutive kept-or-neutral one-knob changes each gain less than ~2x the noise band (< ~2 % here), and every ~5 scored
runs regardless, step back: re-diagnose the binding stage and
consider a structural option from `## Open directions`, and keep some budget for exploratory runs. The GLM-5.2 stage
order is a prior, not a rule; the signal table and steps are a minimum aid, and polishing their trivia is wasted time.

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.
