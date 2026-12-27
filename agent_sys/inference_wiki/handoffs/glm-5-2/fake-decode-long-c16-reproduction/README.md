# GLM-5.2 long-context standalone fake decode benchmark

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:dsa-indexer` `main-kernel:sparse-mla` `main_propose:inprocess` `method:fake-input` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:fixed-length`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/decode_bench_tool_build/README.md).

## Purpose

GLM-5.2 long-context standalone fake decode benchmark.

## Run and environment

GLM-5.2 TP8/EP1 standalone fake-prefill decode, fixed ISL 289652/OSL 774, C16, synthetic KV and simulated MTP acceptance. Eight MI355X GPUs.

## Results

Final r09 synthetic measurement completed 128/128 requests, 989.50 output tok/s on the 8-GPU instance. Recorded three fake-only fixes preserve first rejection proposal, index-K storage/allocation consistency, and physical slot domain. Actual raw benchmark scalar metrics retained.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Reproduce using the original pinned SGLang/image and fake-D working set. Follow the source prepare_workspace and original patch/repro procedure, preserve the exact request lengths, concurrency and MTP mode. Verify benchmark completion and effective shape; compare only matched synthetic decode runs.

## Limitations

Fake KV input and synthetic acceptance cannot establish semantic inference, real PD transport correctness, or actual prefill time. Source comparison with variable-length aggregated AgentX differs in workload and GPU topology; no causal speedup claimed. Source code licensing for the separate archive not independently established; use digest-backed original patches/scripts.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/fake-decode-result.txt)
- [Source artifact 2](content/items/result/source/r09-actual-metrics.json)
- [Source artifact 3](content/items/result/source/benchmark-command.txt)
- [Source artifact 4](content/items/result/source/fake-only-fixes.txt)
- [Source artifact 5](content/items/code/prepare_workspace.py.source.md)
