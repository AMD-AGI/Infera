# Workload and concurrency (closed-loop AgentX)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the overview of the workload side of PD-AgentX tuning. Before any engine lever, it pays to know (1) what the score actually counts, (2) what the agentic workload looks like and how it drifts, and (3) at which client concurrency to measure. The [serving experiment task](../../../tasks/serving-experiment/README.md) covers the sweep; two method sub-items are summarized below (`score-anatomy`, `workload-characterization`).

Where it applies: any PD-disaggregated (prefill leg -> KV transfer -> decode leg) deployment benchmarked with a **closed-loop, multi-turn, long-context agentic replay** (here: InferenceX AgentX, scenario `inferencex-agentx-mvp`, public trace set `semianalysisai/cc-traces-weka-062126`, 393 traces, driven by AIPerf). Each of the CONC lanes replays a session: it waits for its previous turn to finish (plus an idle gap) before sending the next one, so the request rate is an output of the system, not an input.

Transferability: **[agnostic]**. The rules transfer to any model; the numbers (ISL, OSL, peak CONC) are GLM-5.2 on MI355X with this trace set and must be re-measured.

Takeaway for a new model: 1. The score is ~99 % input tokens (cache hits included): tok/s/chip ~ qps x mean ISL. Any delta must be split into a rate part (qps) and a mix part (mean ISL); a "gain" that is only a lighter mix is not more capacity. 2. In the closed loop, lambda = CONC / (idle gap + TTFT + decode time). TTFT inflation lowers qps directly. On the v0.5.21 same-node runs TTFT was the term that moved (5-12 s) while TPOT stayed ~11-15 ms, so qps tracked TTFT there (cross-run correlation, not a controlled split); a teammate's 2P1D comparison (second-hand) shows the opposite trade is possible, so read the full lane cycle, not one latency. 3. The workload is long and heavy-tailed (ISL p50 72k-110k, p99 674k, max 755k) and drifts within one hour (ISL ~100-117k early -> 147-166k late), so the end of the run sets the capacity limit, not the average. The mix differs > 3 % run to run; warm-up requests are `max_tokens=1`. 4. Concurrency is the first-class knob and its peak moves after every capacity or step-time change (C40 -> C56 -> C72-C80 -> C96 -> C104 on GLM-5.2): re-sweep, bracket the peak, replicate (see the [serving experiment task](../../../tasks/serving-experiment/README.md)).

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/items/env/environment.md)

## Results

- **C40 score composition** — input 20,561.9 + output 149.1 = 20,711.1 (reference: -).
- **X1 C44 vs e2j R2 C40 decomposition** — +0.42 % score (reference: e2j R2).
- **llr2 (decode mem 0.95) vs llr1** — 35,997 (reference: llr1 37,392).
- **closed-loop model C40** — 22.6k (model) (reference: actual 22.1k).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/workload-concurrency/README.md)
