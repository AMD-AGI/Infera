# Measurement discipline: is a delta real?

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/measurement-discipline/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

What this node is: the measurement method of the PD-AgentX tuning campaign, i.e. the rules that decide whether a measured difference between two runs is a lever effect, noise, a protocol artifact, a confound or a metric artifact. It is a parent handoff: one child handoff (`warm-stack-protocol`) plus five sub-items written inline below (`one-variable-discipline`, `live-config-verification`, `noise-replicates`, `judge-beyond-score`, `metric-semantics`).

Where it applies: every run of every phase, on any model, any PD shape. It matters most for closed-loop agentic benchmarks (InferenceX AgentX via aiperf), where the request mix is an output of the system (mean ISL 118.7k-122.2k across the C96-C104 runs of the best-stack family; -6.0 % between llr1 and llr2) and where most single levers late in a campaign are worth 0.5-2 %, i.e. inside or at the edge of the run-to-run spread.

Transferability: **[agnostic]**. The concrete metric names and the gauge traps are SGLang / InferenceX examples (**[agnostic, SGLang examples]**); the noise numbers are GLM-5.2 on MI355X and must be re-measured.

Takeaway for a new model (in this order): 1. Before tuning, measure your noise floor: 2-3 unchanged replicates of the reference on the same nodes, and fix one run protocol (fresh vs warm, window length). On GLM-5.2, same-config replicates on the same node pair spread +-0.1 % to +-1 % at C80-C104 (4+4 cross-node), but node-to-node with identical argv reached -9.3 %, and in one same-node series the warm second run scored 7.6-12.6 % above the fresh first run (child `warm-stack-protocol`). 2. Change one variable per run against a named reference, and prove it mechanically: render the full launch command (dryrun) and token-diff it against the reference's rendered command; the diff should show only the intended knob (exploratory multi-variable runs are fine when labelled non-attributable). 3. After bring-up, verify the knob reached the process and the code path engaged (live `/get_server_info`, container env, component startup config line, a per-rank "active" log line). Several "proven" knobs were no-ops. 4. Judge by qps, ISL, TTFT/TPOT, cache-hit parity and stage histograms, not by the score alone: A score change can reflect a different request and length mix; compare the same workload boundary. 5. Know what each metric measures before reading it (dead gauges, event-driven gauges, denominators that lie under PP/DCP, hit-counter semantics that changed between versions). 6. Keep a gain only if it exceeds the measured spread and survives a replicate (or same-sign secondary metrics); otherwise label it neutral / unresolved.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/measurement-discipline/items/env/environment.md)

## Results

- **warm-stack-protocol (child): e2g A2 vs A1, same-node P4D4 C40** — 22114 (reference: e2g A1 19,640).
- **llr35 / llr35r C96** — 47897 (reference: mean of 2).
- **llr14 config x3 C80 (llr14 / llr14r / llr19)** — 42689 (reference: mean of 3).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/measurement-discipline/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/measurement-discipline/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/measurement-discipline/README.md)
