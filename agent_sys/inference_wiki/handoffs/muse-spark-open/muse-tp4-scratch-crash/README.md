# Muse TP4 scratch allocation runtime stability fix

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:auxiliary` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `moe:routed` `attention:swa` `attention:full` `engine:sglang` `hardware:mi355x` `evidence:historical` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Related Wiki task](../../../tasks/tooling-preflight/README.md).

## Purpose

SGLang Muse TP4/EP4 1106, C40, same-node runtime scratch issue. Set HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0.

## Run and environment

[Recorded environment](content/items/env/environment.md).

## Results

The source records repeated scratch-allocation interruptions before the setting and a completed full window after it on the affected node. A second node completed the setting-enabled test.

Successful runtime window, 4,550 completed requests and 3,625 QPS samples, zero observed crash lines; TP1 VRAM stabilized at 185–199 MB free for more than one hour.

[Measured rows](content/items/result/summary.json).

## Reproduction

Take a matching server runtime config and apply the environment flag before starting workers. Check complete measurement windows and error logs on the affected device. Reproduce with the original deployment prerequisites.

Run `sh content/items/command` to check saved evidence on CPU.

## Limitations

Observed successful runtime recovery. One clean complete source observation on the affected node; exact scratch mechanism is not fully established. No serving throughput or output correctness claim follows from stability alone.

## Evidence

- [Source hashes and publication selection](SOURCE.json)
- [Measured result](content/items/result/summary.json)
