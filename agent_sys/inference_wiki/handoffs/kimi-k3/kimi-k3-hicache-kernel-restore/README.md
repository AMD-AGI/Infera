# Kimi-K3 kernel/page-first host-cache restore measurement

**Tags** `agent_sys_type:handoff` `attention:kda` `attention:mla` `bottleneck:kv-transfer` `engine:sglang` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main-kernel:mla` `main_propose:inprocess` `method:cache` `model:kimi-k3` `moe:routed` `scope:aggregated` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/kernel_profiling/README.md).

## Purpose

Kimi-K3 kernel/page-first host-cache restore measurement.

## Run and environment

Kimi-K3 TP8/DCP8 MLA/KDA on MI355X. Dummy host-hit microbench of 11 requests, each with 400k cached tokens; independent real model r4 uses kernel/page_first HiCache and native output gates.

## Results

Host-hit wave duration from direct io 103.1 s to kernel/page_first 5.8 s; device-hit control 6.4/5.7 s. Real r4 GSM8K .9636/.9629, host-reload needle 3/3. The verified transfer function is the relevant scope.

[Structured evidence](content/items/result/summary.json).

## Reproduction

Measure host and device replay separately with the archived mb_extend method. Replace direct/page_first_direct with --hicache-io-backend kernel and --hicache-mem-layout page_first; use the same host-backed working set, inspect scheduler/transfer traces and native host reload needle. Confirm actual DCP page layout.

## Limitations

Dummy microbenchmark plus independent r4 native host-restore gate. Full r4 C44 later hung near full GPU memory, and no high-load E2E performance or stability claim is made. Distinguish transfer launch overhead from host-tier capacity and allocator pressure.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/host-restore-gate.txt)
- [Source artifact 2](content/items/result/source/host-transfer-investigation.txt)
- [Source artifact 3](content/items/code/mb_extend.py.txt)
- [Source artifact 4](content/items/code/hicache_needle.py.txt)
