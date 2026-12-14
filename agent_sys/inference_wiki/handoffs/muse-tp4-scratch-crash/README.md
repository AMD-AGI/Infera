# Muse TP4 mid-run abort `HSA_STATUS_ERROR_OUT_OF_RESOURCES` (4/6 runs on one node): scratch allocation at ~0.2 GB free; `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0` runs clean

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e` `model:muse-spark-open`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/README.md)

## Purpose

When it applies: a ROCm serving engine aborts mid-run with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` and no PyTorch OOM, with "Available Free mem" around 1 GB in the abort line, and the PyTorch memory fraction leaves almost no device memory free after CUDA-graph capture (here `mem-fraction-static 0.86` + `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1` at TP4).

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/muse-tp4-scratch-crash/README.md)
