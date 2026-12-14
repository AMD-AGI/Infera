# Simulated acceptance waives correctness

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/README.md)

## Purpose

What this node is: the pitfall that comes with the standard benchmark knob for speculative decoding (MTP / EAGLE) in SGLang, `SGLANG_SIMULATE_ACC_LEN`. Every GLM-5.2 AgentX throughput number of this campaign (20.7k -> 48.2k tok/s/chip, 2026-09-18..10-28) was measured with it set on the decode leg: 3.61 at MTP depth K5 (EAGLE 5/1/6, the InferenceX GLM-5.2 value) and 2.99 at K3 (EAGLE 3/1/4, the ATOM-derived recipe value, Infera PR

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/sim-acceptance-waiver/README.md)
