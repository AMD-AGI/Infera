# SGLANG_PP_COMM_OVERLAP=1 (PP tensor comm on a dedicated stream)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/README.md)

## Purpose

Transferability: **[agnostic SGLang PP]** (any model served with an SGLang PP prefill under PD; the correctness hazard below applies to any PP prefill whose KV is shipped by an out-of-stream transfer engine such as Mooncake).

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/README.md)
