# Router and request placement

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/router/README.md)

## Purpose

In PD-disaggregated serving, the router makes two choices for every request: a prefill worker/rank and a decode DP rank. It posts the request to both legs. The decode then pre-allocates KV for the full input, the prefill computes the missing prefix and sends the KV, and the decode generates. This branch covers how those two picks were configured, what they actually did on each leg, which policies paid on GLM-5.2 AgentX, and which were rejected.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/router/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/router/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/router/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/router/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/router/README.md)
