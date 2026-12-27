# Muse Spark AgentX Web report

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:auxiliary` `attention:full` `attention:swa` `goal:max-tput` `method:reporting` `method:reproduction` `model:muse-spark-open` `moe:routed` `scope:aggregated`

**Primary evidence** [Validated report handoff](content/README.md)

**Producing task** [di_web_report](../../../tasks/di_web_report/README.md)

## Purpose

Render the original checked Muse Spark C40/C58 operating-point comparison
as a portable report with its machine-readable source data.

## Run and environment

The CPU program leaf ran on 2026-12-18 with Python 3.12.15. The primary
evidence records the [producing environment](content/items/env/environment.md).
The original serving measurements used SGLang TP4/EP4 on MI355X.

## Results

- [Rendered HTML report](content/items/result/report.html)
- [Summary](content/items/result/summary.json)
- [Source comparison evidence](content/items/result/evidence.json)
- [Checked CSV](content/items/result/sweep.csv)

The report preserves 48,417.83903 and 57,685.76332 total tok/s/GPU for C40
and C58, a 19.14% operating-point difference.

## Reproduction

Run the [standalone command](content/items/command) with a new artifact
directory. The [rendering program](content/items/script/render.py) is
included in the Handoff. The producing Task's ASTK validator independently
checks the source summary and regenerates the output.

## Limitations

The recorded serving configurations differ in concurrency and overrides.
Model correctness was unmeasured. This Handoff verifies the report output
and the stated comparison scope.

## Evidence

- [Primary validated content](content/README.md)
- [Original Muse public sweep](../pdx-muse-tp4-c58-public-sweep/README.md)
- [Provenance and validation](SOURCE.json)
