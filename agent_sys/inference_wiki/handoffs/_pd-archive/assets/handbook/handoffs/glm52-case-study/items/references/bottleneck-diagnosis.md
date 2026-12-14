# Bottleneck diagnosis in PD-disaggregated serving

Current campaign procedure: [Hyperloom Forge and external AKLR KB](../../../../../forge-migration.md).
Use `agent-sys-kernel-forge` for new runs; historical tables retain original revisions.

How to find the PD stage that limits closed-loop AgentX throughput, and what to try once you have found it.
Read this before you spend GPU hours on any lever. In a closed loop, improving a stage that does not bind
does not raise the score. It only moves where requests wait.

Citation convention: `handoff:<node_id>` = `<handbook>/handoffs/<node_id>/` (README.md + items/; `<handbook>` = the
skill directory, or `$AGENT_SYS_TASK_PACKAGE/assets/handbook` inside a task run). An inline sub-item is cited as `handoff:<parent> (sub-item <id>)`.
All GLM-5.2 numbers below are perf numbers under **simulated MTP acceptance** (`SGLANG_SIMULATE_ACC_LEN`
3.61 for EAGLE 5/1/6, 2.99 for 3/1/4). They are not correctness claims, and the final 48k stack garbles under
real acceptance (`handoff:best-stack-garble`). Numbers are **[specific]** to GLM-5.2-MXFP4 on MI355X with
SGLang v0.5.19/0.5.21/0.5.22-based images and Mooncake. The method is **[agnostic]**.

Main sources: `handoff:bottleneck-localization` (sub-items `matched-load-step-time`, `request-tracing`),
`handoff:capacity-probe-truncation`, `handoff:bottleneck-history`, `handoff:decode` (sub-item
`decode-bound-diagnosis`), `handoff:kv-transfer` (sub-item `transfer-metric-semantics`),
`handoff:measurement-discipline` (sub-item `metric-semantics`), `handoff:concurrency-sweep` (sub-item
`saturation-signatures`), `handoff:analysis-toolkit`.

---

## 1. The PD request lifecycle (SGLang names)

Each request passes through these states. The verdict rule in section 4 reads which state fills up.
Source: SGLang PD code read (2026-09-20) and a teammate's end-to-end lifecycle write-up (second-hand, 2026-09-23).

| # | leg | state | log counter (`Prefill batch` / `Decode batch` line) | holds KV? | what the request waits for |
|---|---|---|---|---|---|
| P-a | prefill | **Bootstrap** queue | `#bootstrap-req` | no | handshake, then the decode's pre-allocation (decode prealloc must finish first while `optimistic_prefill_attempts=0`, the default) |
| P-b | prefill | **Waiting** queue (state 1, "prefill input") | `#queue-req`, `#pending-token` | prefix only | the PrefillAdder: chunk budget, cache match, host load-back |
| P-c | prefill | forward / chunking | `Prefill batch` lines themselves | yes | GPU; an unfinished chunked request is re-run before new requests are admitted |
| P-d | prefill | **Inflight** queue (state 2, "prefill outbound") | `#inflight-req`; gauge `num_prefill_inflight_queue_reqs` | **yes, pins prefill KV** | last chunk sent -> transfer `KVPoll.Success` polled -> `release_kv_cache` |
| D-a | decode | **Prealloc** queue (state 3, "decode admission") | `#prealloc-req` | no | request slot, metadata slot and **KV for the full input** |
| D-b | decode | **Transfer** queue (state 4, "decode transfer-in") | `#transfer-req` | **yes (allocated, not retractable)** | KV arriving from prefill (includes prefill queue + compute under early allocation) |
| D-c | decode | Waiting queue | decode `#queue-req` | yes | prebuilt extend batch |
| D-d | decode | **Running** batch (state 5) | `#running-req`, `token usage`, `#retracted-req` | yes | GPU step; capped by the per-rank max running |

Coupled pairs (same requests seen from both legs): prefill `#bootstrap-req` <-> decode `#prealloc-req`;
prefill `#inflight-req` <-> decode `#transfer-req`. Overlapping waits are **not additive**. The decode KV-holding
set is transfer + waiting + running. Under the default "early" allocation the decode pins the whole input KV
from admission until generation ends, through the prefill queue and compute (`handoff:decode-admission-policy`).
Per-rank caveat: SGLang prints one stat line per forward per DP rank (`[DPn TPn EPn]`). `max_running_requests`
is printed twice in `server_args`; the second value (passed / dp_size) is the effective per-rank cap.

## 2. What to read, and what each reading really means

### 2.1 Signals per leg (read at the operating concurrency, steady window, warm-up excluded)

| signal | where | what it says | trap (`handoff:measurement-discipline` sub-item `metric-semantics`, `handoff:kv-transfer` sub-item `transfer-metric-semantics`) |
|---|---|---|---|
| decode busy fraction / GPU use | decode step time x steps vs wall; `rocm-smi` 1-s probe | ~0.93-1.0 = decode is the service bottleneck | `use %` is coarse; confirm with step logs |
| decode step ms vs busiest-rank running | `Decode batch` lines (1 per 40 steps per DP rank) | matched-load step cost (section 5) | raw TPOT moves with load |
| decode `#prealloc-req` fraction > 0 ("prealloc-wait") | `Decode batch` lines | admission blocked: decode KV or slots bind | 40-52 % of prealloc time on GLM fell at usage < 0.95, so capacity is not the only cause |
| decode `token usage`, `pre-allocated usage` | `Decode batch` lines | running KV ~ token usage - pre-allocated usage | gauge `pending_prealloc_token_usage` is never assigned (always 0) |
| decode `#transfer-req` | `Decode batch` lines | requests whose KV is still arriving | can be a mirage: decode reserved slots and waits for prefill; cross-check prefill `#inflight-req` |
| decode `#retracted-req` | `Decode batch` lines | memory pressure | should be ~0; GLM never retracted in the probed runs |
| prefill `#queue-req`, share of bins with a queue | `Prefill batch` lines (PP0 for a PP prefill) | prefill service binds when queue is non-empty most of the time | prefill `num_running_reqs` gauge can hold a stale last-batch value |
| prefill `#bootstrap-req` | `Prefill batch` lines | prefill waits for decode allocation = **decode back-pressure** | shows up as prefill time, not decode time |
| prefill `#inflight-req` | `Prefill batch` lines; gauge | KV send outstanding; the only transfer-saturation signal | inflight time includes Success-poll lag |
| stage histograms | /metrics `queue_time_seconds`, `per_stage_req_latency_seconds{stage=prefill_transfer_kv_cache}`, `kv_transfer_latency`, `kv_transfer_total_mb`, decode `kv_transfer_alloc` | per-request stage time, bytes per request | see 2.2; difference the cumulative histograms over the window |
| process CPU | `top -H` per container | HTTP / TokenizerManager / detokenizer saturation | the DP controller busy-polls at 100 % even idle; not a signal |
| prefix hit | prefill log `cached / prompt tokens` | prefill capacity health | client `gpu_hit` swung 0.37-0.50 while the log hit stayed 0.963-0.966 (cause unknown); v0.5.22 changed server hit-counter semantics |

### 2.2 Transfer metric semantics (code read; never derive bandwidth from a wait)

| metric | what it measures (code read) | GLM-5.2 consequence |
|---|---|---|
| `prefill_transfer_kv_cache` stage / "inflight" | `send_kv_chunk(last_chunk)` enqueue -> `KVPoll.Success` polled once per prefill loop iteration -> `release_kv_cache` | includes poll lag; not link time |
| `kv_transfer_latency` | if Mooncake leaves `transfer_latency_s` unset: completion (PP consensus Success) - last-chunk entry | under PP4 prefill a ~1.5 s floor at C80 = ~4 PP0 iterations (431-433 ms each); 0.2-0.6 s at low load; size correlation r <= 0.2; corr 0.93-0.96 with prefill_forward |
| `kv_transfer_speed_gb_s` | whole-request size / last-chunk interval | a ratio, not a bandwidth |
| `kv_transfer_total_mb` | multiplied by the KV replica factor | per-request volume 7.3-8.1 GB avg on same-node v0.5.21 (whole context re-sent each turn) |
| decode transfer wait / `decode_transferred` | decode transfer-queue entry -> waiting-queue entry; under early allocation starts before the prefill forward | covers prefill queue + forward + transfer (mean 6.43 s in one PP4 run) |
| decode allocation wait | appears as prefill `kv_transfer_bootstrap_ms` and decode `kv_transfer_alloc_ms`, not in the prefill transfer stage | averages agree in every run checked, e.g. 4.95 / 4.93 / 4.97 s (same-node v0.5.21, C64) |

Wire check: on GLM-5.2 (MLA latent, ~48 KB/token) on the 4+4 stack RDMA averaged ~8 % of line rate (max
65.9 GB/s, 0 retransmits), so the wire was not the limit there. This does not transfer to other models: a dense
GQA model can carry a KV cell several times larger (our arithmetic, not measured: 80 layers x 8 KV heads x
head_dim 128 x bf16 x K+V = 327,680 B/token, ~6.8x GLM-5.2). For a new model compute the wire budget first:
bytes/s = KV cell x mean ISL (whole context, decode radix off) x qps, compared with the sum of rail line rates;
above ~50 % of line rate treat the wire as a candidate stage (symptom row in section 10). **Transfer is exonerated when the sender's outbound queue (`#inflight-req`) stays shallow**,
whatever the computed bandwidth. A per-block transfer model (65,536 x 41 KiB blocks) was refuted by production
logs showing ~9 MiB contiguous blocks.

## 3. Little's-law residence

For each stage: **residence(stage) = mean over samples of (sum over DP ranks of the stage gauge) / lambda**,
with lambda = profiled successful requests / profiling duration. Sample /metrics every 5 s per rank.
Stages: prefill queue, bootstrap, running (forward), inflight (KV send); decode prealloc, transfer, waiting, running.

Validate before use (closure checks):
- decode `#running / lambda` = e2e latency - TTFT within 0.05-0.28 s in all 9 windows checked (GLM same-node
  v0.5.21, C40/C44); `TTFT - #transfer / lambda` = 0.64-0.97 s (pre-admission + first token). If closure fails, fix
  the window or the gauge before reading anything;
- sum of prefill residences vs TTFT within ~2 s;
- a teammate's per-request stage seconds summed over the hour matched the sampled gauges (C80 prefill waiting
  14.948 vs 14.966; decode transfer wait 25.255 vs 25.271) (second-hand).

Worked example (same-node 1P1D P4D4, TP4/DP4 DP-attention both legs, v0.5.21, run q1 = that phase's best recipe):

| residence s | C44 | C48 | C52 |
|---|---|---|---|
| prefill queue | 2.01 | 3.55 | 5.15 |
| prefill forward | 2.59 | 3.27 | 3.43 |
| prefill KV send (inflight) | 4.54 | 6.52 | 8.23 |
| decode transfer queue | 7.04 | 11.02 | 14.95 |
| decode running | 12.79 | 12.05 | 12.69 |
| decode prealloc | 0 | 0 | 0.02 |

Reading: decode residence flat, queue and KV-send residence growing -> the extra concurrency is absorbed
upstream of decode (single run per concurrency). The stage whose residence grows with load is the candidate.

Closed-loop accounting: lambda = C / (client gap + TTFT + decode time) (`handoff:workload-concurrency` sub-item
`score-anatomy`). At C40/C44 only lambda x e2e = 21-26 requests were in the system (lanes idle between turns);
+4 lanes added +3 % lambda (1.171 -> 1.207) and nearly doubled the transfer-queue residence. Account for every
lane: at C80 (llr7r, a replicate of the then-best 4+4 run) decode running ~41-46, decode transfer ~16-19,
prefill inflight ~8.5-9.0, bootstrap 2.35-2.74, queue 3.3-4.0, the rest on the client.

Little's law also splits a gap into per-token vs per-request parts: requests decoding ~= output rate x TPOT. Two
stacks with ~43 decoding requests and similar TPOT differ in req/s and TTFT, not in per-token speed (inference).
A high "effective decode concurrency" (rate x residence) can mean slow decode, not more load: read it with step speed.

## 4. The verdict rule: the queue grows upstream of the bottleneck

| verdict | state pattern | confirm with |
|---|---|---|
| **prefill-bound** | P-b (`#queue-req`) deep or non-empty most bins; P-d (`#inflight-req`) shallow; decode running well under cap; decode GPU has slack | prefill GPU busy; prefill-side knob moves the score |
| **prefill capacity-bound** (prefix cache) | prefill queue + low GPU hit vs theoretical; prompt tokens actually computed high; prefill `token_usage` p90 high | one-leg capacity probe (section 6) |
| **transfer-bound** | P-d (`#inflight-req`) deep **and** D-b deep; prefill and decode compute both have slack | per-transfer timing at the send boundary (pack / queue / post); never from waits |
| **mirage (not transfer)** | D-b (`#transfer-req`) high while P-d (`#inflight-req`) low | decode reserved slots and waits on prefill queue/compute; read the prefill rows |
| **decode-bound (compute)** | decode busy ~0.93-1.0; matched-load step cost dominates; TTFT gains do not raise decode generation | decode-only change moves step p50 and score |
| **decode-bound (KV / admission)** | D-a (`#prealloc-req`) frac > 0 high; KV usage ~0.9+; prefill `#bootstrap-req` grows (back-pressure); D-b often drops | decode-only KV probe or decode mem fraction step |
| **front-end-bound** | server stages sum to far less than client TTFT; HTTP/TokenizerManager process ~100 % CPU | tokenizer workers / detokenizer workers |

Rules that came out of withdrawn readings:
1. "The most loaded side" is not "the bottleneck" unless a resource is at its limit. A bottleneck claim needs two
   independent pieces of evidence: TTFT segmentation (histogram differences) **plus** process CPU / GPU / KV
   evidence. A decode "GPU-bound" reading was once a TokenizerManager at 101 % CPU.
2. Confirm by **moving** the bottleneck: write the predicted shift down first, then rebalance (P:D, one-leg
   capacity, a faster decode). A worked example in the bottleneck-finder skill (DSv4-Pro, not GLM): 1P1D -> 2P1D
   moved the jam from prefill `#queue-req` to decode `#prealloc-req` with ~1.8x throughput. On GLM, making the
   decode faster moved the queue upstream into prefill (llr3 -> llr7, section 7).
3. Do not name a bottleneck from TTFT shares or throughput alone. At C40 a TTFT decomposition said
   "prefill/transfer is the critical path"; busy fractions (decode 0.93-0.96 per DP) and matched-load step
   regression showed decode was saturated.
4. A bottleneck is per operating point. On GLM it changed between C40, C44 and C48 on the same stack, and seven
   times over the campaign (`handoff:bottleneck-history`). Re-diagnose after every structural win and at every new
   concurrency. Record a lever that did nothing on a non-binding leg as "non-binding at this point", not "rejected".

## 5. Matched-load step time (decode)

In a closed loop, faster upstream stages raise the number of requests the decode holds, and slower steps raise
residence, which raises running. Raw TPOT comparisons therefore reverse causality.

Method (`handoff:bottleneck-localization` sub-item `matched-load-step-time`):
- From decode logs (one line per 40 steps per DP rank) take the median step time and bin it by the **busiest DP
  rank's** running requests (DP ranks step in lockstep, padded to the busiest rank). Binning by total running left a
  spurious 1.6-2.0 ms/step residual. With a TP (non-DPA) decode there is one batch: bin by total `#running-req`.
- Apply a reference run's per-bin curve to the candidate's load distribution; report the residual.
- Compare decode **layouts** by decode output rate = running x accept / step (tokens per ms per decode group), not
  TPOT or step time.

| case | finding | evidence |
|---|---|---|
| cross-node vs same-node TPOT 15.7 vs 12.2-12.7 ms (C56) | same per-step cost at equal busiest-rank load (bin [9,12): 16.0 vs 15.4-16.0 ms); pooled same-node curve predicted the cross-node TPOT within +0.08..+0.15 ms; cross-node simply decoded more at once (4-DP running 23 vs 15) | experiment; "faster transfer -> bigger batches" is an untested hypothesis |
| DPA4 vs DCP4 decode (same 4 GPUs, C40) | ~1.25 vs ~1.11 tok/ms (DCP4 ~9-11 % less output) although DCP4 had higher running | experiment, derived from log means |
| C40 reference curve | busiest-DP running 3/4/5/6/7/8 -> 33.9/36.0/37.9/43.0/45.1/46.2 ms | experiment |
| decode step p50 as attribution metric (4+4 stack) | 55.3 (C96 base) -> 44.6 (K3) -> 43.3 (FP8 draft) -> 42.1 (GEMM csv) -> 42.3 ms; changes that did not move step p50 were neutral e2e, ones that raised it lost | experiment (log-derived) |
| control for single-variable prefill runs | step @16 busiest-rank running 42-43 ms, @24 51-52 ms in all six of a teammate's C104 prefill-knob runs | second-hand; a prefill-only change that alters this table is not single-variable |
| concurrent transfers vs step | step medians with transfers in flight vs none at matched running: 60.8 vs 62.1 ms (16-19), 68.2 vs 68.9 ms (20-23) | transfers did not slow the decode step (same-node, DCP4) |

## 6. Capacity probes (causal, before you build the real lever)

| probe | how | GLM-5.2 result | handoff |
|---|---|---|---|
| one-leg synthetic capacity (MoE truncation) + **capped control** | keep 8 or 128 of 256 routed experts on ONE leg; freed HBM goes to that leg's KV; control arm = same truncation with KV capped back (`--max-total-tokens`) | same-node C48: prefill-only 8 experts 25,905 (+16.1 % vs 22,306), 128 experts 25,297 (+13.4 %), decode-only 23,591 (+5.8 %), capped control 22,489 (+0.8 %) -> prefill KV capacity, not MoE compute; n = 1 per arm, different nodes | `handoff:capacity-probe-truncation` |
| faithful capacity ladder | step one leg's `--mem-fraction-static` and read the score ordering | same-node C48, fresh A1 series ordered by prefill KV tokens/rank: 2.43 M (x8pc control) 21,591 -> 2.54 M (mem 0.90) 21,859 -> 2.65 M (mem 0.92) 23,003; mem 0.90 A2 23,127 vs mem 0.88 22,306 (+3.7 %, other node); single runs | `handoff:prefill-kv-capacity` (sub-item `prefill-mem-fraction`) |
| decode capacity step | decode mem fraction +0.01 ~ +54,700 tokens/rank (v0.5.19 image) / ~+61,600 (v0.5.22 stack) | 0.93 -> 0.95 KV +4.2 %, 47,447 -> 47,957 (+1.1 %) at C96 (after K3 + FP8 draft freed memory); 0.96 48,806 at C104 (+1.2 %, unreplicated, qps flat) | `handoff:decode-mem-fraction` |
| P:D rebalance / instance count | add a prefill instance or change the ratio and watch the queue move | teammate (second-hand): one prefill instance beat two by +27.7 %/GPU at C64 (23,241 vs 18,202); one PP4 prefill saturates between C88 and C112 (~3.0 req/s); 2P(PP4)+1D reached 38,392 at C176 (16 GPUs) | `handoff:shape-pd-ratio-instances` |

Rules: when a hack changes two things (capacity and compute), add an arm that undoes one. The uncapped delta is an
upper bound for a faithful lever of that size. Never carry absolute capacity knobs from a synthetic model back to the
real one. Check retractions and peak usage before buying decode capacity. Trace the provenance of any remembered
synthetic number: a remembered "26k" came from another config.

## 7. When was the decode the limiter? (GLM-5.2 data points)

`handoff:decode` (sub-item `decode-bound-diagnosis`). Peak decode KV usage alone did not mean decode-bound.

| point | decode readings | verdict | evidence |
|---|---|---|---|
| same-node C40 (v0.5.21) | busy 0.93-0.96 per DP; step ~23-26 ms + ~3.0-3.5 ms per request on the busiest rank; prealloc > 0 0 %; generation per DP ~328-344 tok/s constant | decode-bound by step cost; admission never bound | experiment |
| same-node C44 | prealloc queue empty 100 % of time; 0 retractions; per-DP max usage 0.79-0.96; only transfer-queue KV grew (node #transfer 5.0 -> 10.1) | KV did not bind | experiment ("not the limiter" rests on occupancy, inference) |
| same-node C48 | per-DP max usage 0.77/0.99/0.92/0.91 (p90 0.58-0.78), prealloc 0, retract 0 | first read as decode-KV-bound; the one-leg probe gave decode KV only +5.8 % vs prefill KV +13-16 % | experiment |
| teammate P8D8 C80 | decode KV used mean 35.94 %; 38/9651 requests hit admission rejection; removing all decode alloc time would cut TTFT ~34 ms | decode KV not the bottleneck (shape-dependent: at P8D4 it was) | second-hand |
| 4+4 C80 (llr7) | usage mean 0.81-0.83, >= 0.95 in 23-28 % of time; P(prealloc > 0 \| usage >= 0.95) 0.53-0.60; ~180k tokens per running request | KV-capacity pressure (whether it limits throughput: inference) | experiment |
| 4+4 C96 (llr24 = C96 run of that stack) | decode GPUs 100 % (min 98), VRAM 286-288 of 288 GiB; KV mean 0.90; prealloc-wait 0.59; prefill GPUs 61-81 %; prefill bootstrap-req 7.2 (C80 0.8); C80 -> C96 +20 % lanes gave +2.3 % req/s | **decode-bound (compute + KV)** | experiment (3-min 1-s probe + logs) |
| 4+4 C104 (best stack + a teammate's PP chunk-wait patch v3, base 48,360; second-hand) | prefill queue non-empty in 82 % of bins (63 % after HC500 + eviction headroom); prefill knobs +2.6..+4.6 % | the queue moved back to prefill | second-hand experiment |

Within-run drift: at C96 decode running (4-rank sum) rose to ~66 and fell to ~36 while KV usage stayed 0.86-0.93,
as ISL grew from ~100k to 147k-169k in the last 20 min (correlation). Judge late-run windows separately.

## 8. Saturation signatures (past the knee)

`handoff:concurrency-sweep` (sub-item `saturation-signatures`). Read in this order: score / output / completions ->
TTFT and errors -> effective prefill vs decode concurrency -> aggregate vs per-user decode rate -> actual vs
theoretical hit -> ITL last.

| signature | GLM-5.2 measurement |
|---|---|
| cliff, not plateau | v0.5.19 P4D4: C40 19,799 -> C56 14,676 -> C72 8,764 -> C96 3,028 |
| prefix-hit collapse | server GPU hit 93.9 % -> 65.0 % -> 27.3 % -> 11.5 % while theoretical stays ~95.7 % |
| ITL/TPOT improve while throughput collapses | ITL mean 13.58 -> 11.08 ms (C40 -> C96); survivors decode in small batches. **Never read ITL as a capacity signal** |
| prealloc-wait fraction marks the peak (empirical) | C80 0.11 / C88 0.35 / C96 0.59; K3 stack C96 0.35 / C104 0.58 (peak) / C108 0.73 / C112 0.90; peak near 0.5-0.6 |
| in-flight transfers pin prefill KV | in-flight share of prefill KV C48 12-14 %, C56 21-23 %, C64 28-32 % |
| timeouts grow | `KVPoll.WaitingForInput` 1800 s timeouts: garble-free stack C88 1 / C96 5 / C104 14, 17 / C112 21 |
| survivor bias | failed requests skew to long ISL (teammate P8D8 C256 failed mean ISL 396,554 vs survivors 83,649, second-hand) |

## 9. Procedure (ordered)

1. Fix the measurement first: warm-stack protocol, noise band, live-config audit (`handoff:measurement-discipline`,
   `handoff:warm-stack-protocol`). Know the per-GPU denominator of your topology (PP/DCP metadata lied once: /5
   instead of /8).
2. Run the real workload at the operating concurrency for the full scored duration; take the steady window (GLM:
   skip ~10 min, drop the last 3 min; AgentX warm-up requests are `max_tokens=1`, so decode gauges read 0 for ~19
   min).
3. Per leg, compute the section 2.1 signals (`bneck.py`, `qseries.py`, `llsum.py`, `extract_pd_stats.py` from
   `handoff:analysis-toolkit`), the Little's-law residences, and a 1-s node probe (GPU use, VRAM, per-core CPU, RDMA
   counters).
4. Apply the section 4 rule. Write down the verdict, the confidence, and the predicted effect of moving the bottleneck.
   Before ranking levers, read the binding stage's code path and search upstream for it (section 12).
5. If it is a capacity question, run a one-leg probe with a control (section 6) before a faithful lever.
6. Attack the binding leg with one variable per run (table below); read score **and** qps, ISL, TTFT/TPOT, stage
   histograms and decode step p50 (`handoff:measurement-discipline` sub-item `judge-beyond-score`).
7. After every structural win, re-sweep concurrency (`handoff:concurrency-sweep`) and repeat from step 3.
8. If server stages are well understood but client TTFT is much larger, go to request-level tracing (`handoff:bottleneck-localization`
   sub-item `request-tracing`): join per-request P/D records by client RID + bootstrap room, or difference engine
   histograms over 150 s windows plus per-process CPU.

## 10. SYMPTOM -> LIKELY STAGE -> LEVERS

Effects are GLM-5.2 measurements on the stack named. Single runs unless stated; noise band ~1-2 % on the 4+4 stack
(`handoff:measurement-discipline` sub-item `noise-replicates`). "2nd-hand" = a teammate's measurement.
Skip levers whose `[arch:]` / `[layout:]` tag your model or layout lacks (`model-intake.md` I9); `[specific]` gains are
priors only.

| symptom (at the operating C) | likely stage | lever -> measured GLM-5.2 effect -> handoff |
|---|---|---|
| prefill `#queue-req` non-empty most bins, queue_time p90 ~10+ s, per-rank imbalance on a TP/DP-attention prefill | prefill scheduling / load imbalance | PP4 x TP1 prefill: queue p90 13.74 s (dcpx11) / 15.85 s (dpax1) -> 0.14 s at C56; ppdc1 27,426 vs dcpx11 25,197 (+8.8 %, both DCP4 decode, but a bundle: SPF, write_back, no OffloaderV2 and other changes went in together) -> `handoff:prefill-pp4-tp1`; `--pp-async-batch-depth 1` +2.5 % (PP0 1.74 -> 1.99 batch/s) -> `handoff:prefill-pp4-tp1` (sub-item `pp-async-batch-depth`); `SGLANG_PP_COMM_OVERLAP=1` +1.7 % mean of 3, but the main garble cause -> `handoff:pp-comm-overlap` |
| prefill queue driven by a few huge-miss requests (queue p50 ms, tail > 10 s) | prefill head-of-line blocking | shortest-prefill-first +15.4 % (2nd-hand 2P1D, 30,659 -> 35,377; TTFT max 685 s) -> `handoff:prefill-spf`; PP chunk 8192 (16384 -2.2 %) -> `handoff:prefill` (sub-item `prefill-chunk-size`, under `prefill-scheduling`) |
| prefill queue + low GPU prefix hit vs theoretical, high computed prompt tokens, prefill `token_usage` p90 high | prefill device KV / prefix capacity | prefill mem 0.88 -> 0.90 (2.43 M -> 2.54 M tok/rank; 23,127) -> `handoff:prefill-kv-capacity`; OffloaderV2 expert offload G3 vs G4 +2-4 % (gain vs no offload never isolated) -> `handoff:offloaderv2`; probe first -> `handoff:capacity-probe-truncation` |
| prefill PP0 stalls in eviction (`evict_for_alloc` / event sync), queue at C104 | prefill HiCache eviction | eviction headroom 512K tokens 48,360 -> 49,807 / 49,631 (+2.6-3.0 %, 2nd-hand) -> `handoff:hicache-evict-headroom`; host tier size (450 -> 50 GB/rank -9.1 %, confounded; HC500 +3.2 % 2nd-hand but over the DRAM budget) -> `handoff:hicache` |
| prefill `#inflight-req` deep, transfer stage seconds, decode `#transfer-req` deep, wire idle | KV send path (sender side) | same-node HIP IPC -> cross-node RDMA rail i<->i: +14.4 / +16.9 % at C56 (confounded: node pair, decode NUMA, ISL 4-7 % lower) -> `handoff:shape-same-vs-cross-node`, `handoff:same-node-hip-ipc`; hashed sender-queue shard +8.2 % under DCP (same-node avg 9.98 -> 2.16 s) -> `handoff:sender-queue-shard`; DCP GPU pack fix [layout: DCP decode only] 19,997 -> 24,753 (+23.8 %) -> `handoff:dcp-pack-fix`; transfer failures: cross-rank Mooncake fix (teammate P8D8 C80: 51 -> 0 failures, node tok/s +5.6 %, 2nd-hand) -> `handoff:cross-rank-fix`, rail mapping -> `handoff:rail-pinning` |
| per-rail NIC tx near line rate, transfer stage seconds, prefill `#inflight-req` deep | KV transfer wire (bandwidth) | never observed on GLM-5.2 (RDMA ~8 % of line rate); candidate levers, untested on GLM-5.2: smaller KV dtype (FP8), decode radix if the engine allows it (`handoff:context-resend-decode-radix`), more rails / P:D placement (`handoff:rail-pinning`); compute the wire budget first (section 2.2) |
| decode `#transfer-req` high while prefill `#inflight-req` low | not transfer: decode reserved slots and waits for the prefill ("mirage") | treat as prefill-side; use the prefill rows above, not transfer levers -> `handoff:bottleneck-localization` |
| `kv_transfer_latency` ~1.5 s floor, flat in size, tracks PP iteration | not the wire: PP consensus wait | do not chase bandwidth; chunk size moves it (16384: transfer p50 2.0 -> 3.0 s) -> `handoff:kv-transfer` (sub-item `transfer-metric-semantics`) |
| bytes per request ~ whole context every turn | context re-send (no decode prefix cache under MTP) | decode radix opt-in patch cut transfer MB p50 864 -> 45 but -4.0 % (DP imbalance) -> `handoff:context-resend-decode-radix`. Without EAGLE/MTP the flag `--disaggregation-decode-enable-radix-cache` is only off by default (default False): an open lever, untested here (gate it) |
| decode busy ~0.95-1.0, step dominates at matched load, TTFT gains do not raise score | decode step compute | custom decode kernel overlay [specific GLM-5.2 kernels; pattern agnostic] +18.9 % (34,288 -> 40,780) -> `handoff:kf-decode-overlay`; MTP K3 [arch:MTP]: step 55.3 -> 44.6 ms, +4.8 % -> `handoff:mtp-depth`; GEMM retune [aiter/ROCm; workflow agnostic] +0.9 % -> `handoff:aiter-gemm-retune`; index_share [arch:DSA+MTP] +0.9 %, TPOT -3.4 % (hazard: decode memory access fault on idle DP ranks without the idle-path fix, `handoff:index-share-maf`) -> `handoff:index-share-for-mtp`; draft FP8 [arch:MTP+MoE] +1.0-1.4 % -> `handoff:spec-decoding` (sub-item `draft-quantization`); decode custom AR +0.4 % on a DPA4 decode (on a TP decode read the all-reduce share from your step profile) but garbles -> `handoff:decode` (sub-item `decode-collectives`), `handoff:custom-ar-garble`; operator shares -> `handoff:decode-step-anatomy` |
| decode prealloc-wait high (GLM-5.2: 0.5-0.6+), KV usage ~0.9+, prefill `#bootstrap-req` rising, decode VRAM full | decode KV capacity / admission | decode mem 0.93 -> 0.95 +1.1 %, 0.96 +1.2 % (unreplicated) -> `handoff:decode-mem-fraction`; DCP decode mem 0.85 -> 0.88 with all-rank empty_cache 25,941 -> 27,685 (+6.7 %) -> `handoff:allocator-empty-cache`; sizing -> `handoff:decode-kv-capacity`; late allocation / in-flight caps rejected (runshare -3.8 %, prefill_complete inconsistent) -> `handoff:decode-admission-policy`; lower concurrency to the knee -> `handoff:concurrency-sweep` |
| prealloc-wait on one DP rank while others have KV room; busiest/mean running 1.4-1.6 | decode DP imbalance (count-based picks) | router R2 decode-demand pick: 34,288 -> 36,543 (+6.6 %) -> `handoff:router-r2-decode-demand`; found by gap analysis -> `handoff:gap-analysis-vs-reference`; lockstep/padding -> `handoff:decode` (sub-item `decode-dp-balance`) |
| decode step jumps between nearby batch sizes; eager steps; coarse capture | decode graph set | coarse 11-size capture list -8.9 % (41,679 -> 37,990); max-running = graph max -> `handoff:decode-max-running-graph-bs` |
| DCP decode with higher running but lower output rate | decode layout | DPA4 beat DCP4 behind the same PP4 prefill: 34,288 (C80) vs DCP4 sweep best 31,128 (C72) / 31,076 (C80); matched C80 pair 34,288 vs 31,076 (DCP mem 0.88 vs DPA 0.95 also differ); DCP step ~30 % slower at equal load (fixed-N A/B 55.5 vs 41.9 ms at N = 24; teammate 92 vs 71 ms at 52 running, 2nd-hand) -> `handoff:decode-dpa-vs-dcp`; DCP step levers -> `handoff:dcp-step-levers` |
| client TTFT >> server stage sum; decode HTTP/TokenizerManager ~100 % CPU | decode front-end CPU | `--tokenizer-worker-num 4` +13.6 % (2nd-hand 3P1D C144, 22,238 -> 25,269; neutral on our stacks) -> `handoff:decode` (sub-item `decode-frontend-cpu`) |
| score flat or falling with more lanes; TTFT p90 rising; ITL falling; hit collapsing; timeouts | past the knee | step concurrency back below the knee found by the sweep (on GLM-5.2 the knee sat at prealloc-wait ~0.5-0.6, empirical, one stack family); C112 -6.3 % vs C104 -> `handoff:concurrency-sweep` |
| a gap to a reference kit on the same shape | unknown | reproduce it verbatim (37,392 vs 37,310), then diff stage by stage per rank -> `handoff:gap-analysis-vs-reference` |
| first-round score low, later rounds fine; draft steps eager | MTP seed missing on prefill (not a stage bottleneck) | prefill carries EAGLE flags: cold 33,793 -> 34,582 (+2.3 %; -0.8 % vs a warm run 34,862; 2nd-hand) -> `handoff:prefill-mtp-seed` |

## 11. Watch out

- **Simulated acceptance != correctness.** Every number above was measured with forced acceptance; the 48k stack
  garbles under real acceptance (`handoff:sim-acceptance-waiver`, `handoff:best-stack-garble`).
- **Mix drift.** AgentX is closed loop and the mix differs > 3 % between runs; ISL grows within a run. Report qps and
  ISL next to the score.
- **Decode gauges refresh only on decode batches.** They read 0 during warm-up, and in one sweep every decode series
  was frozen (std 0 over 46,322 scrapes) while logs showed 1.4-4.9 running. Check std/min/max; prefer `Decode batch`
  log lines.
- **Resident KV ~100 % is not exhaustion.** Separate used (non-evictable), evictable and free; a teammate's prefill
  showed 7.44 % non-evictable at 99.868 % resident (second-hand).
- **Idle ranks report accept length 0.** Count only ranks whose counters moved.
- **Scrape gaps.** Log them, never zero-fill; use first/last counter deltas over the window.
- **KV-send (inflight) residence is ambiguous.** It spans "last chunk sent -> transfer Success polled"; whether it is
  wire time or waiting for the decode acknowledgement was not established. Time the send boundary before blaming it.
- **Mechanisms are mostly observed, not proven.** The P6 queue shift upstream and the C96 within-run drift were
  measured but not explained; the transfer-to-batch-size link is a hypothesis.
- **Most rows are single runs**, often on different nodes; node-to-node spread reached ~9-10 % with identical argv.

## 12. Analysis toolbox per stage (before you spend GPU hours)

Use this with the analysis gate in `references/tuning-flow.md`: once a stage is suspected, read its code, search
upstream, and read the trace or log that separates the hypotheses. The code locations are SGLang module paths and
symbols as cited in the GLM-5.2 handoffs (v0.5.19-v0.5.22 trees); names drift between versions, so locate them with
LSP / serena symbol search (find the symbol, then its references and callers) rather than by path. Starting points,
not an exhaustive map.

| stage | code to read (module : symbol) | metrics / logs / traces that discriminate | upstream search (`gh search ... --repo sgl-project/sglang`) and GLM-5.2 example |
|---|---|---|---|
| prefill scheduling / queue | `managers/schedule_policy.py` : `PrefillAdder`; `managers/scheduler.py` : `get_new_batch_prefill`; `managers/scheduler_pp_mixin.py` (PP) | `Prefill batch` `#queue-req`, `#pending-token` per rank (PP0 for PP); queue_time histogram quantiles; per-rank request counts | `issues "prefill load imbalance dp attention"`, `prs "schedule policy"`, `prs "pipeline parallel prefill"`; GLM-5.2 levers here: `handoff:prefill-pp4-tp1`, `handoff:prefill-spf` |
| prefill device KV / HiCache | `mem_cache/` : `evict_for_alloc`; `managers/cache_controller.py` (write policy, load-back) | cached / prompt tokens in the prefill log; non-evictable vs evictable usage; PP0 time inside eviction / event sync | `prs "hicache write_back"`, `prs "hicache"` filtered by your version; GLM-5.2: #42553 (GTT host pool), #28534 / #35043 (staged write-back gating) (`handoff:hicache`) |
| KV send (sender side) | `disaggregation/prefill.py` : `send_kv_chunk` and the inflight-queue poll; `disaggregation/mooncake/conn.py` : `add_transfer_request`, `transfer_worker`; `disaggregation/common/dcp_pack.py` (DCP) | `#inflight-req`; log-only timers at the send boundary (queue / pack / post / poll); per-rail NIC tx counters | `issues "mooncake transfer slow"`, `prs "disaggregation transfer queue"`, also `--repo kvcache-ai/Mooncake`; GLM-5.2: timers showed the pack at 91 % of send time (`handoff:dcp-pack-fix`; upstream revision sglang #46819, draft) |
| KV wire | Mooncake transfer engine config (rails, QPs, dest-device affinity) | per-rail NIC bytes/s vs line rate; retransmits; wire budget arithmetic (section 2.2) | `issues "rdma bandwidth"` in `kvcache-ai/Mooncake`; GLM-5.2: wire ~8 % of line rate, never binding |
| decode admission | `disaggregation/decode.py` : `DecodePreallocQueue`, `pop_preallocated`, `pop_transferred` | `#prealloc-req` fraction, `token usage`, `pre-allocated usage`, `#retracted-req`; prefill `#bootstrap-req` | `issues "decode preallocation"`, `prs "allocation policy"`; GLM-5.2: roadmap issue #43699, PRs #40703 (`prefill_complete`) and #40238 (host receive); host receive ruled out for MLA/DSA + Mooncake by code read (`handoff:decode-admission-policy`) |
| decode prefix reuse | `--disaggregation-decode-enable-radix-cache` argument check; `mem_cache/` radix cache | `kv_transfer_total_mb` per request vs context length | `prs "disaggregation decode radix cache"`; GLM-5.2: sglang #40857 (merged 2026-10-14) allows EAGLE with decode radix on later bases (`handoff:context-resend-decode-radix`) |
| decode step | `models/<model>.py`; `speculative/` (draft / verify); `model_executor/runner/eager_runner.py` (idle / eager paths); `distributed/device_communicators/custom_all_reduce.py` | `Decode batch` step time binned at matched load (section 5); graph-mode kernel table (`references/measurement.md` section 11); eager-collective line count | `issues "<model family> decode slow"`, `prs "<kernel or backend name>"`, also `--repo ROCm/aiter`; GLM-5.2: the idle-path memory fault had an upstream equivalent (sglang #45156; ours #45483 closed as duplicate) (`handoff:index-share-maf`) |
| decode front end | `managers/tokenizer_manager.py`, detokenizer process | per-process CPU (`top -H`); client TTFT vs the server stage sum | `issues "tokenizer manager cpu bottleneck"`; GLM-5.2: tokenizer workers helped only where the front end was CPU-bound (second-hand) |
| faults / garbles | the kernel named by the fault; its call sites and the metadata it reads | ROCm debug agent (kernel + pc), code-object disassembly, call-site guards armed before graph capture; correctness bisect across flags | `issues "memory access fault"`, `issues "garbled output pd"`; GLM-5.2: `handoff:index-share-maf`, `handoff:pp-comm-overlap` |

How to read the result: if the code read shows the lever cannot engage for your config (flag unread, kernel not
reached by your shapes, path gated off), or upstream already reports the effect on a comparable setup, the run may be
unnecessary or can be replaced by a cheaper discriminator. An upstream search that finds nothing is weak evidence
("absence is from search only"); say so. Upstream reports are second-hand until reproduced on your stack.
