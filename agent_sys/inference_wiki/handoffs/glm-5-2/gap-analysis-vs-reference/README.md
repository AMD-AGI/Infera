# Reproduce the stronger reference, then gap-analyze stage by stage

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/gap-analysis-vs-reference/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This node is a **method**, not a knob. When someone else's kit (a teammate, a vendor recipe, a published CI number) beats your stack on the same workload, do not argue about configs. Do three things in order:

1. **Align the measurement** (duration, warm-up, scheduler caps, client version, scoring denominator) so the two numbers are comparable at all. 2. **Reproduce the reference verbatim on your own nodes** (same kit, same image recipe, image IDs checked on both nodes). If you land within noise, the reference becomes your differential reference (differential-testing baseline): every later change is one variable against it, and hardware/cluster effects are separated from config effects. 3. **Gap-analyze stage by stage**: compare completed requests, TTFT split by request-lifecycle stage and by decode DP rank, per-rank request counts, step time (TPOT/ITL), transfer stage, and prefill queue/forward. Find the ONE stage that differs; everything that is equal is ruled out with data, not with reasoning.

- **Bottleneck it targets:** any; it is how you find which stage differs from a faster reference. It is a sub-method of bottleneck localization. - **Transferability:** [agnostic]. Stage names below are SGLang PD names; any engine that exports per-stage request latency histograms per DP rank supports the same procedure.

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/gap-analysis-vs-reference/items/env/environment.md)

## Results

- **ppda1 (our own 4+4 stack) vs the reference** — 34288 (reference: 37310).
- **teammate cross-cluster P8D8 C80, aligned vs our C80** — 20517.14 (reference: 19513.23).
- **teammate aligned vs its own unaligned 1200 s run** — 20517.14 (reference: 16891.12).
- **teammate B4 recipe reproduced on our cluster (output tok/s/GPU)** — 171.43 (reference: 171.95).

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/gap-analysis-vs-reference/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/gap-analysis-vs-reference/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/gap-analysis-vs-reference/README.md)
