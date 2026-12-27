# Muse TP4 C40 calibrated capture-to-replay attribution

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `scope:aggregated` `layout:aggregated` `model:muse-spark-open` `attention:full` `attention:swa` `moe:routed` `engine:sglang` `hardware:mi355x` `stage:d` `method:calibrated-profiling` `bottleneck:kernel` `evidence:historical` `goal:max-tput`

**Primary evidence** [Successful source projection](content/README.md)

**Producing task** [Calibrated server profiling](../../../tasks/calibprof_server_profile/README.md).

## Purpose

Demonstrate actual capture-to-replay attribution in four live server ranks.

## Run and environment

[Source environment](content/items/env/environment.md) and [capture config](content/items/kit/config/calibprof-tp4-c40-v180p3.json). Capture C40 with 20 VERIFY steps per rank.

## Results

All four processes resolved 21,900 VERIFY and 2,680 DRAFT graph dispatches per process to captured HIP calls. Zero unattributed dispatches and causality violations; all retained smoke gates passed.

- [Aggregate result](content/items/result/summary.json)
- [Capture attribution](content/items/result/capture_attrib.jsonl)
- [Saved per-rank tables](content/items/result/table.md)

## Reproduction

Run `sh content/items/command` from this Handoff; CPU replay checks the saved aggregate and attribution totals. The original live procedure is the calibrated profiling Task above.

## Limitations

This is a diagnostic example with actual source capture data. The external raw traces are referenced by their [content hashes](content/items/result/traces.sha256). The retained evidence does not establish a throughput gain or a newly measured GPU profile.

## Evidence

- [Source revision and publication inventory](SOURCE.json)
- [Capture analysis](content/items/kit/analysis/capture_attrib.py)
- [Capture smoke gate](content/items/result/smoke/validate-capture.json)
