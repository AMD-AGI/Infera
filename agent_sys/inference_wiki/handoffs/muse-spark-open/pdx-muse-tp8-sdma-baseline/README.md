# Muse TP8 SDMA setting removes observed VERIFY slow mode

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `method:profiling` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/kernel_profiling/README.md).

## Purpose

Muse TP8 C96, SGLang 1020, same-node profiler windows under the FOOWW baseline, HSA_ENABLE_SDMA=0 versus 1.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

Changing SDMA to 1 reduced mean sampled VERIFY from 66.4 to 48.3 ms. The source observes elimination of the slow mode in the captured comparison.

Actual bounded profiler captures from all ranks. P1b had 29 fast and 16 slow VERIFY steps at approximately 48.3/102.8 ms; P2b recorded 49/49 fast steps, zero slow.

[Measured rows](content/items/result/summary.json).

## Reproduction

Use the recorded config and calibrated/kernel profiling Task to collect equivalent capture windows. Replay checks the source observations and file hashes; the original complete traces are referenced by digest.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

One trace per configuration, nearby but unequal live batch populations. This is measured runtime/profile behavior; the precise mechanism and whole-serving throughput are outside this evidence claim.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
