# Muse public C40 and C58 sweep evidence

**Tags** `scope:aggregated` `goal:max-tput` `kind:handoff` `stage:all` `engine:sglang` `hardware:mi355x` `model:muse-spark-open` `arch:moe` `workload:agentic` `method:sweep` `method:experiment-review` `method:reporting`

Source ID `pdx-muse-tp4-c58-public-sweep` is a draft-tier historical handoff
with an original evidence seal. The public copy carries the original replay
command, validator inputs and public launch recipes. Source locators were
redacted or redirected to their corresponding public workflow. The numeric
fields, comparison class and release-time uncertainty remain as recorded.
The paired [experiment review task](../../../tasks/agentx_experiment_review/README.md)
validated and sealed this copy using the original two validators. See the [content manifest](manifest.yaml) and [validator verdicts](validation.yaml). Validator environment zone paths were omitted from the published metadata.

Use the [handoff](content/README.md) when a campaign needs to report both a
throughput movement and the cost in TTFT or interactivity. C40 to C58
improved total throughput by 19.14% across two sweep runs. Those workloads
had different concurrency and some different serving overrides, so the
record supports an operating-point comparison. Model quality was unmeasured.
The experiment itself used colocated serving. The assessment method
transfers to both colocated and PD runs.

Open the [machine-readable record](content/items/result/summary.json) for
source locators, formulas, timings and bounds. Run `./items/command` from
the content directory in a Python environment with `jsonschema` for the
local arithmetic check. The two public InferenceX workflows and the exact
recipes are linked from the record.


The retained aggregate artifacts came directly from the two public
InferenceX `results_bmk` artifacts. Their bytes match the archived source
SHA-256 values. The [C40 aggregate](content/items/result/c40-agg_bmk.json)
and [C58 aggregate](content/items/result/c58-agg_bmk.json) make the selected
rows available offline. Read row `conc=40` or `conc=58` and its
`request_metrics.throughput.per_gpu.total_tput_tps` field to trace the
reported comparison back to both source values.
