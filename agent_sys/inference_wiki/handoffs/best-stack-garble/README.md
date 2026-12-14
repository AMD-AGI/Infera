# Case: the 48k stack garbles under real acceptance

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/best-stack-garble/README.md)

## Purpose

This is a correctness case study, not a throughput lever. The best GLM-5.2 PD-AgentX stack was built one variable at a time under **simulated** MTP acceptance. It reached 48,204 tok/s/GPU (llr37 = the best-stack run: C104, mean of 3). With **real** acceptance the same stack produced garbled text. A teammate's 200-prompt GSM8K probe had 10 garbled answers. The long-context needle test passed 13/64 at 16k and 2/16 at ~86k tokens, against 64/64 on a clean config.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/best-stack-garble/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/best-stack-garble/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/best-stack-garble/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/best-stack-garble/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/best-stack-garble/README.md)
