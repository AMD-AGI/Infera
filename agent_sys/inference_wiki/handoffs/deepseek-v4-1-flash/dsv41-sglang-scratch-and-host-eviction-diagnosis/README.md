# DeepSeek-V4.1 SGLang scratch and host-memory eviction diagnosis

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `model:deepseek-v4-1-flash` `attention:csa2` `attention:swa` `moe:routed` `engine:sglang` `hardware:mi355x` `scope:di` `layout:pd-disaggregated` `goal:max-tput` `stage:p` `stage:d` `bottleneck:runtime` `method:diagnosis` `method:allocator`

**Primary evidence** [Selected source projection](content/README.md)

**Producing task** [Related Wiki Task](../../../tasks/tooling-preflight/README.md)

## Purpose

Collect evidence for distinct GPU scratch and host page migration stalls and reproduce a working operational configuration.

## Run and environment

2026-11-30, MI355X, SGLang 6be0d75ae 1P1D, P/D rank-local VRAM allocation and HiCache/Engram host pools. Source uses `HSA_NO_SCRATCH_RECLAIM=1`, compatible memory fractions 0.85/0.84, `SGLANG_ENGRAM_HOST_GTT=1` and `HSA_USERPTR_FOR_PAGED_MEM=0` for the verified GTT configuration.

[Recorded environment](content/items/env/environment.md).

## Results

The source separated GPU scratch/reclaim startup and queue stalls from KFD host page migration by capturing process-level `evicted_ms`, runtime error signatures and per-stream trace progress. With compatible scratch reserve and memory fractions P0.85/D0.84, a 1P1D run completed. With HIP GTT backing for Engram and HiCache and the recorded role environment, r46b completed without the prior freeze and `evicted_ms=0` across all four engine processes during the run. The source recorded actual smoke and run progress on related configurations and retained the limitations of bundled environment changes.

[Selected measured data](content/items/result/summary.json).

## Reproduction

Check the actual ROCm OOR/private-segment scratch errors independently of KFD page-eviction counters. Preserve process/rank mapping, capture `evicted_ms` deltas and matched trace stages; verify host-pool allocation path and actual memory headroom. Apply the qualified source environment only where compatibility is established and rerun native smoke plus the measured workload.

## Limitations

The operational fixes were bundled with source layout and environment changes. Exact isolated throughput and a final native correctness comparison are not established. Do not infer that every stall is host migration; observe the corresponding counters.

## Evidence

- [Source manifest and artifact hashes](SOURCE.json)
