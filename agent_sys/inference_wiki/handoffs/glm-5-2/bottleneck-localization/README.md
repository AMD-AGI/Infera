# Locate the binding PD stage (queue states, Little's law)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

**What this is.** The parent method of the bottleneck-localization branch: how to name the one stage of a prefill/decode-disaggregated (PD) pipeline that limits closed-loop throughput, before spending GPU time on levers. It applies to every PD deployment and every bottleneck (prefill compute, prefill KV/prefix capacity, KV transfer, decode admission/KV capacity, decode step, front-end CPU). Transferability: **[agnostic]**. Counter names below are SGLang PD names; any engine that exports per-stage queue gauges and per-stage latency histograms supports the same procedure.

**The method in five lines.** 1. Map the engine's counters onto five pipeline states (prefill input, prefill outbound / KV send, decode admission (pre-allocation), decode transfer-in, decode running vs its cap). **The queue grows immediately upstream of the slowest stage** and stays near-empty downstream of it. 2. Turn the queue gauges into per-stage residence times with Little's law (residence = mean over samples of the gauge summed over DP ranks / request rate). Validate by closure: on GLM-5.2 decode `#running / lambda` matched the client's `e2e - TTFT` within 0.05-0.28 s in all 9 windows checked (the source note rounds this to "0.2 s"). 3. A queue only names a **candidate**. Call it the bottleneck only when a resource on that side is at its limit (GPU busy ~0.93-1.0, KV full with a pre-allocation queue, a process at 100 % CPU, a queue that keeps growing with load). Two independent direct evidences, contradictions resolved first. 4. For decode, compare step cost **at matched load** (bin the median step by the busiest DP rank's running count), never raw TPOT: in a closed loop TPOT moves with load, and load moves with the upstream stages. 5. Confirm the reading by **moving the bottleneck** (one-leg capacity/speed probe, P:D rebalance, concurrency step) with the predicted shift written down beforehand; re-run the whole read after every structural win.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/items/env/environment.md)

## Results

- **closure validation (9 windows)** — 0.05-0.28 s (reference: client e2e - TTFT).
- **q1 residence C44/C48/C52** — P queue 2.01/3.55/5.15 s; KV send 4.54/6.52/8.23 s; D transfer 7.04/11.02/14.95 s; D running 12.79/12.05/12.69 s (reference: C44).
- **residence C40 -> C44 warm** — KV send 2.95 -> 5.25 s; P queue 0.97 -> 2.26 s; D transfer 4.54 -> 8.19 s (reference: e2g A2 C40).
- **prealloc-wait gauge, llr21 config** — C80 0.11 / C88 0.35 / C96 0.59 (reference: scores 43,716 / 44,233 / 44,432).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md)
