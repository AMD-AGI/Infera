# PP4 x TP1 prefill instead of TP4/DP4-attention prefill

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/README.md)

## Purpose

This branch covers one structural change to the prefill leg of a PD-disaggregated deployment, plus the knobs and pitfalls that came with it. The 4-GPU prefill instance was switched from TP4 with DP4 attention (DPA, one KV pool and one scheduler per rank, plus OffloaderV2 weight offload) to a single pipeline-parallel instance: TP1 x PP4, stage k on GPU k, layer partition 20/20/20/18, chunk and max-prefill-tokens 8192.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/README.md)
