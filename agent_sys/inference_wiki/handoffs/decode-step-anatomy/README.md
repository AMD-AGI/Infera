# Decode step anatomy and operator cost model

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/README.md)

## Purpose

What it is: a measured decomposition of one decode step of an MTP (EAGLE / NextN) speculative-decoding decode leg into its forward passes and its operator groups, plus a per-call cost table that lets you predict what a kernel win is worth before running end to end. It is the "where does the decode time go" reference behind the kernel work (`kf-decode-overlay`) and the method node for profiling under graphs (`kernel-profiling-graphs`).

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/decode-step-anatomy/README.md)
