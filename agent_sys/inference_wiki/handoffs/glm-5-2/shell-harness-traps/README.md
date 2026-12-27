# Shell and harness traps

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/shell-harness-traps/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

This node is a **pitfall catalogue** for the bash harness that drives PD-disaggregated benchmark rounds (layered config files -> rendered `docker run` per leg -> router -> AgentX client -> metrics samplers -> orchestrator/queue/guard scripts driven over ssh or a cluster remote-exec shim). It applies to any campaign that runs many hour-long rounds unattended, whatever the model. Transferability: **[agnostic]** (bash/zsh/procps semantics); the concrete file names and incidents are **[specific]** to the GLM-5.2 harness.

None of these traps changes model throughput by itself. They cost node-hours and, worse, they **silently change what was measured**: a JSON knob loses its last character, an empty "off" value becomes the default "on" value, an override set before `source` is wiped, a queued run starts from the wrong parent, a server-side rate is averaged over a window that is half idle, or a checker reports "0\n0" and aborts a healthy deployment. Over the GLM-5.2 campaign (2026-09-18 -> 2026-10-28) they were hit repeatedly; the recorded losses include ~30 min of node time (stop that killed its own shell), 30 min (round-name reuse), 70 min unnoticed (driver died on a transport error after A1), a client that died at 89 % of a 1-hour window, and a published prefill compute rate halved (15.7k instead of 30.8k tok/s, teammate run).

Successful diagnostic/tool output and applicable measurement controls.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/shell-harness-traps/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/shell-harness-traps/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/shell-harness-traps/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/shell-harness-traps/README.md)
