# Custom decode kernel overlay (sparse MLA, indexer logits/top-k, MoE)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/README.md)

## Purpose

It applies when the decode leg is the binding stage and the decode GPU is ~100 % busy inside the step (here: the EAGLE TARGET_VERIFY forward of a DSA + MoE + MTP model on MI355X / gfx950). It does not help when the decode is waiting on KV transfer, admission or the router.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/README.md)
