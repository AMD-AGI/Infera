# FOOWW: free out-of-window SWA slots so hybrid-SWA prefix hits survive (+5.4 / +5.8 / +6.3 % same-node, Muse TP4 C40)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e` `model:muse-spark-open`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/muse-fooww-prefix-reuse/README.md)

## Purpose

This node covers one env-only lever for SGLang serving of a **hybrid sliding-window-attention (SWA) model** with the unified radix cache, chunked prefill and long multi-turn prefix reuse (AgentX): `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1` ("FOOWW"). It was measured on Muse Spark Open 816B-A42B (MXFP4, DFlash draft) on one MI355X node, **colocated (no prefill/decode split)**.

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/muse-fooww-prefix-reuse/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/muse-fooww-prefix-reuse/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/muse-fooww-prefix-reuse/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/muse-fooww-prefix-reuse/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/muse-fooww-prefix-reuse/README.md)
