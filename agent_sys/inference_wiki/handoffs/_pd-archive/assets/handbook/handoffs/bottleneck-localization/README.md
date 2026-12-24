# Locate the binding PD stage (queue states, Little's law)

Completed diagnostic/reproduction procedure and selected observed outputs.

**What this is.** The parent method of the bottleneck-localization branch: how to name the one stage of a prefill/decode-disaggregated (PD) pipeline that limits closed-loop throughput, before spending GPU time on levers. It applies to every PD deployment and every bottleneck (prefill compute, prefill KV/prefix capacity, KV transfer, decode admission/KV capacity, decode step, front-end CPU). Transferability: **[agnostic]**. Counter names below are SGLang PD names; any engine that exports per-stage queue gauges and per-stage latency histograms supports the same procedure.

**The method in five lines.** 1. Map the engine's counters onto five pipeline states (prefill input, prefill outbound / KV send, decode admission (pre-allocation), decode transfer-in, decode running vs its cap). **The queue grows immediately upstream of the slowest stage** and stays near-empty downstream of it. 2. Turn the queue gauges into per-stage residence times with Little's law (residence = mean over samples of the gauge summed over DP ranks / request rate). Validate by closure: on GLM-5.2 decode `#running / lambda` matched the client's `e2e - TTFT` within 0.05-0.28 s in all 9 windows checked (the source note rounds this to "0.2 s"). 3. A queue only names a **candidate**. Call it the bottleneck only when a resource on that side is at its limit (GPU busy ~0.93-1.0, KV full with a pre-allocation queue, a process at 100 % CPU, a queue that keeps growing with load). Two independent direct evidences, contradictions resolved first. 4. For decode, compare step cost **at matched load** (bin the median step by the busiest DP rank's running count), never raw TPOT: in a closed loop TPOT moves with load, and load moves with the upstream stages. 5. Confirm the reading by **moving the bottleneck** (one-leg capacity/speed probe, P:D rebalance, concurrency step) with the predicted shift written down beforehand; re-run the whole read after every structural win.

## Source and conditions

Original recorded handoff: `bottleneck-localization`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| closure validation (9 windows) | 0.05-0.28 s | client e2e - TTFT |
| q1 residence C44/C48/C52 | P queue 2.01/3.55/5.15 s; KV send 4.54/6.52/8.23 s; D transfer 7.04/11.02/14.95 s; D running 12.79/12.05/12.69 s | C44 |
| residence C40 -> C44 warm | KV send 2.95 -> 5.25 s; P queue 0.97 -> 2.26 s; D transfer 4.54 -> 8.19 s | e2g A2 C40 |
| prealloc-wait gauge, llr21 config | C80 0.11 / C88 0.35 / C96 0.59 | scores 43,716 / 44,233 / 44,432 |
| prealloc-wait gauge across measured K3 stack | C96 0.35 / C104 0.58 / C108 0.73 / C112 0.90 (measured wait fraction, not a throughput claim) |  |
| matched-load: cross-node vs same-node TPOT | residual +0.15 / +0.08 ms | pooled same-node curve (noise -0.17..+0.13 ms) |
| decode output rate DCP4 vs DPA4 | ~1.11 tok/ms | DPA4 ~1.25 tok/ms |
| step p50 attribution (4+4 C96/C104) | 55.3 -> 42.3 ms | llr24 |
| request accounting llr7r C80 | D running ~41-46, D transfer ~16-19, P inflight ~8.5-9.0, P bootstrap 2.35-2.74, P queue 3.3-4.0 | 80 lanes |
| TTFT decomposition (21,696 run) | queue 1.10 / bootstrap 0.02 / compute 2.28 / KV transfer 1.91 s | client TTFT 5.61 s (sum 5.31) |
| tokenizer plateau (teammate 3P1D C176) | decode TTFT 31.7 s vs prefill done 2.84 s |  |
| cohort Little check (teammate P8D8 C80) | P waiting 14.948 vs 14.966; D transfer wait 25.255 vs 25.271 | sampled gauges |
| child capacity-probe-truncation | 25905 | q1 22,306 |
| child gap-analysis-vs-reference | 37392 | teammate 37,310 |
| child bottleneck-history | 7 phases |  |

### Little's-law residence and closure (tool) [agnostic]

residence(stage) = mean over 5-s samples of (sum over DP ranks of the gauge) / lambda; lambda = profiled ok requests /
duration. Phases: prefill `num_queue_reqs`, `num_prefill_bootstrap_queue_reqs`, `num_running_reqs`,
`num_prefill_inflight_queue_reqs`; decode `num_decode_prealloc_queue_reqs`, `num_decode_transfer_queue_reqs`,
`num_queue_reqs`, `num_running_reqs`. Validation table (same-node v0.5.21, C40/C44; 6 of the 9 windows; e2g/e2c/e2b4/X1 are
runs of that round, A1 fresh / A2 warm):

| window | tok/s/chip | lambda req/s | TTFT mean s | e2e s | #run / lambda | e2e - TTFT | #transfer / lambda |
|---|---|---|---|---|---|---|---|
| e2g A2 C40 warm | 22,114 | 1.181 | 5.30 | 17.60 | 12.14 | 12.30 | 4.47 |
| e2c C40 warm | 21,696 | 1.167 | 5.61 | 18.13 | 12.47 | 12.52 | 4.75 |
| e2b4 C44 fresh | 20,347 | 1.141 | 9.01 | 23.07 | 14.19 | 14.06 | 8.35 |
| e2c C44 fresh | 20,524 | 1.151 | 8.03 | 22.82 | 14.51 | 14.79 | 7.19 |
| e2g A1 C40 fresh | 19,640 | 1.100 | 7.61 | 21.74 | 13.91 | 14.13 | 6.89 |
| X1 C44 warm | 21,773 | 1.207 | 9.02 | 20.66 | 11.78 | 11.64 | 8.35 |

The same identity was checked by a teammate from the other direction (second-hand, P8D8 C80, v0.5.19): cohort
demand = sum of per-request stage seconds / 3600 vs the sampled gauge: prefill waiting 14.948 vs 14.966, decode
transfer wait 25.255 vs 25.271; at C112 prefill waiting 58.021 vs 58.433. Later on our own stack the TTFT split
queue / run / inflight summed to TTFT within ~2 s.

## Procedure

Commands with placeholders: `items/command`. Scripts: `items/code/` (sampler, residence, busiest-rank binning);
the batch-line tools (`bneck`, `extract_pd_stats`, `step_quantiles`) live in the `analysis-toolkit` handoff.

### Decision guide (which child / sub-item applies when, in order)

| step | situation | use | measured effect on GLM-5.2 |
|---|---|---|---|
| 0 | always, at every operating point | this node: five-state read + Little's-law residence + resource evidence | localized the limiter without tracing; closure within 0.3 s; e.g. q1 C44 -> C52 prefill queue 2.01 -> 5.15 s, KV send 4.54 -> 8.23 s, decode running 12.79 -> 12.69 s (flat) |
| 2 | a stronger external number exists (teammate kit, vendor CI) | child `gap-analysis-vs-reference` | verbatim reproduction 37,392 vs 37,310 (+0.2 %); our 34,288 gap located in decode pre-allocation wait -> router R2 +6.6 % (36,543) |
| 3 | a capacity limit is suspected and it is unclear which leg | child `capacity-probe-truncation` | prefill-only KV +50.8 % -> 25,905 vs 22,306 (+16.1 %); capped control 22,489 (+0.8 %) -> prefill KV capacity, not MoE compute |
| 4 | a reading must be confirmed | move it: one-leg probe, P:D rebalance or a concurrency step, prediction written first | C80 -> C96 (+20 % lanes) gave +2.3 % req/s, extra requests waited for decode KV (prealloc-wait 0.11 -> 0.59) |
| 5 | server stages add up to far less than client TTFT | inline `request-tracing` + per-process CPU | (second-hand) decode TTFT 31.7 s vs prefill done 2.84 s -> HTTP/TokenizerManager at 99.9 % CPU -> `--tokenizer-worker-num 4` |
| 6 | after every structural win or concurrency change | re-run step 0; child `bottleneck-history` is the worked example | faster decode (step 70 -> 50 ms) moved the queue upstream: prefill queue-req 1.17 -> 2.87 (llr3 -> llr7) |

### Knobs / instruments (no engine knob; these are measurement settings)

| instrument | exact form used on GLM-5.2 | what it gives |
|---|---|---|
| `/metrics` sampler, 5 s | `metrics_sampler.py OUT.tsv DURATION 5 decode=http://<decode-node>:<port> prefill=http://<prefill-node>:<port>` | per-DP gauges: `num_queue_reqs`, `num_prefill_bootstrap_queue_reqs`, `num_running_reqs`, `num_prefill_inflight_queue_reqs`, `num_decode_prealloc_queue_reqs`, `num_decode_transfer_queue_reqs`, `token_usage`, `gen_throughput`, `cache_hit_rate`, host-pool use |
| Little's-law residence | `residence.py TSV DATE HH:MM:SS HH:MM:SS QPS` (window = benchmark "Phase profiling" start/complete; QPS = profiled ok requests / duration) | seconds per request in each stage; mean/max of usage gauges |
| batch-line stats | `Decode batch` lines (one per 40 forwards per DP rank) and `Prefill batch` lines (PP0 for a PP prefill), steady window = skip 10 min, drop last 3 min | per-rank running, token usage, `#prealloc-req` mean and fraction > 0, `#transfer-req`, step ms (= running x accept / gen tok/s), prefill `#queue-req`, `#pending-token`, `#bootstrap-req`, `#inflight-req` |
| stage histograms | `sglang:per_stage_req_latency_seconds{stage,dp_rank}`, `queue_time_seconds`, `kv_transfer_total_mb`, decode `kv_transfer_alloc`; teammate protocol: prefill `queue_time_seconds`, `kv_transfer_bootstrap_ms`, `kv_transfer_latency_ms`, `e2e_request_latency_seconds`; decode `kv_transfer_alloc_ms`, `queue_time_seconds`, `time_to_first_token_seconds`, `inter_token_latency_seconds` | per-request stage time; **difference two snapshots** over the window (histograms are cumulative) |
| resource probe | 1-s GPU use / VRAM / power per leg; per-process CPU of the HTTP/TokenizerManager process, detokenizer, schedulers | is a resource at its limit |
| busiest-rank binning | `busiest_rank_binning.py <ref TSVs> <candidate TSVs>` | matched-load per-token cost and the residual vs a reference curve |
| Mooncake transfer metrics (optional) | `MC_TE_METRIC=1`; sum the per-thread "Transfer Engine Throughput" lines per timestamp | corroborates a transfer verdict |

### Procedure (suggested order; adapt to what you already know)

The steps are a minimum bar for a bottleneck claim, not a checklist to polish: skip what a previous read already
answers, and do not spend tokens on table formatting or trivia. The safety-relevant parts are the closure check and
the two-evidence rule, because wrong readings cost GPU hours on GLM-5.2 (two were withdrawn).

0. Cheap analysis first (no GPU run): read the gauge and queue code paths and any existing logs/metrics listed in
   `## Open directions`, write the candidate stages as named hypotheses, and decide which run would discriminate
   between them. If existing logs already separate them, skip the probe run.
1. Run the real workload at the operating concurrency for the full scored window (3600 s here), with the sampler
   running on both legs. Record client qps, mean ISL, TTFT/TPOT, completed requests.
2. Five-state table (mean / p95 / max per state per rank, steady window): prefill `#queue-req`, prefill
   `#inflight-req`, decode `#prealloc-req`, decode `#transfer-req`, decode `#running-req` vs the per-rank cap.
   Walk the verdict rule (below).
3. Little's-law residences per stage, and the closure check: decode `#running / lambda` vs `e2e - TTFT`
   (GLM-5.2: 0.05-0.28 s), and `TTFT - #transfer / lambda` (0.64-0.97 s = pre-admission + first token). If closure
   fails, fix the window or the gauge before reading anything.
4. Request accounting: place every in-flight request of the closed loop in a stage (decode running, transfer,
   prefill inflight / bootstrap / queue, client think/tool time). It tells you which stage holds the concurrency and
   what a concurrency increase will fill.
5. Resource evidence for the candidate side: GPU busy fraction, KV usage with the pre-allocation queue, per-process
   CPU (exclude known busy-poll processes), step time at matched load. Aim for two direct evidences before calling
   it the bottleneck; with one, call it a candidate.
6. Confirm by moving it: write down the predicted shift, then run a one-leg probe (`capacity-probe-truncation`), a
   P:D change, or a concurrency step. If the jam does not move as predicted, the label was likely wrong.
7. Apply the lever of the binding leg (one variable per run). Re-run steps 2-5 after every structural win and at
   every new concurrency. If about three consecutive kept-or-neutral one-knob changes on that leg each gain less
   than ~2x the noise band (GLM-5.2: < ~2 %), and every ~5 scored runs regardless, step back to step 0 and consider the structural options in `## Open directions`.

### Verdict rule (five states)

| reading | states |
|---|---|
| prefill-bound | prefill input queue deep, prefill outbound shallow, decode running well under its cap |
| transfer-bound | prefill outbound (KV computed, awaiting send / ack) deep; only then is transfer the limiter |
| decode-bound | decode admission (pre-allocation) deep and decode running / KV at its cap; outbound shallow; transfer-in often drops |
| mirage | decode `#transfer-req` high while prefill `#inflight-req` low: decode reserved slots and waits on prefill, not a slow wire |
| front-end bound | server-side stages sum far below client TTFT; HTTP/TokenizerManager process at ~100 % CPU |

**Decision rule.** Spend GPU time only on the knobs of the leg whose queue is non-empty most of the time and whose
resource is at its limit at the operating point. A lever for a non-binding stage that shows no score change is
"non-binding at this point", not "rejected forever"; re-test it after the limit moves.

## Applicability

Applied to GLM-5.2-MXFP4 (DSA sparse attention, 256-expert MoE, EAGLE MTP, fp8_e4m3 KV) served with SGLang PD disaggregation and Mooncake KV transfer on 8 x MI355X nodes: same-node 1P1D P4D4 (KV over HIP IPC) and cross-node P4D4 on SGLang v0.5.21-based images, and the cross-node 4+4 shape (one PP4 x TP1 prefill instance, TP4/DP4 DP-attention decode, KV over RDMA) on a v0.5.22-based image, all under the InferenceX AgentX closed loop with 3600 s scored windows. Every throughput reading used simulated MTP acceptance (3.61 or 2.99) and carries no correctness claim; the P8D8 tracing, 3P1D and tokenizer-plateau evidence is second-hand. Counter names are SGLang PD names; the method applies to any PD engine that exports per-stage queue gauges and latency histograms.

## Watch out

1. A deep queue names a candidate, not the bottleneck. Require two direct evidences, such as differenced stage histograms plus a resource at its limit (GPU busy, KV full with a pre-allocation queue, a process at 100 % CPU); a decode-GPU-bound reading turned out to be the single-process HTTP/TokenizerManager at 99.9 % CPU.
2. Do not name a bottleneck from TTFT shares or throughput: a C40 TTFT decomposition that blamed prefill and transfer was withdrawn once decode busy fractions of 0.93-0.96 per DP rank were read.
3. In a closed loop, slower decode steps raise residence, running count and TPOT together, so raw TPOT misleads. Compare decode cost at matched load binned by the busiest DP rank's running count; binning by total running invented a 1.6-2.0 ms/step residual.
4. Check Little's-law closure before reading residences: decode #running / lambda matched client e2e - TTFT within 0.05-0.28 s here. If closure fails, fix the window (profiling phase only) or the gauge first.
5. Know the gauge semantics: the prefill num_running_reqs gauge can be a stale last-batch snapshot, pending_prealloc_token_usage is never assigned (always 0) in this SGLang version, decode gauges refresh only on decode batches, and histograms are cumulative including warm-up, so difference two snapshots. The DP controller's 100 % CPU is a busy poll, not a signal.
6. Waits overlap and are not additive: a decode pre-allocation wait shows up on the prefill side as bootstrap time. KV-send (inflight) residence spans last chunk sent to transfer Success and does not separate wire time from waiting for the decode acknowledgement.
7. Closed-loop lanes idle between turns: lambda x e2e was 21-26 requests of 40 lanes, so adding lanes can add little lambda and mostly lengthen a queue. A high effective concurrency can mean a slow decode rather than more load, so read it with step time and completion rate.
8. Thresholds are empirical for this stack: the pre-allocation-wait peak band (0.5-0.6) and every reading here used simulated MTP acceptance, so re-read the gauges for the configuration you will ship. Re-diagnose after every structural win and concurrency change; the limit differed at each of seven successive readings in this campaign.
