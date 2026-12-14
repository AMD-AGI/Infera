# Case: decode custom all-reduce garbles the MTP path

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/custom-ar-garble/README.md)

## Purpose

This is a correctness case study, not a throughput lever. On ROCm (MI355X, aiter), SGLang's custom all-reduce (`ca_comm`, aiter `CustomAllreduce`) is on by default and is a small decode optimization. During the GLM-5.2 tuning campaign it was the cause of garbled output twice, in two different deployments, and a suspect a third time:

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/custom-ar-garble/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/custom-ar-garble/README.md)
