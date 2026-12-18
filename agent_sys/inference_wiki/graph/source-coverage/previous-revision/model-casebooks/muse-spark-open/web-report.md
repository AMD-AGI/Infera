# Publish a checked AgentX Web report

**Tags** `scope:aggregated` `goal:max-tput` `kind:index` `stage:all` `method:reporting` `method:reproduction` `method:experiment-review` `model:muse-spark-open` `attention:swa` `attention:full` `moe:routed`

Use [experiment review](../../../../../tasks/agentx_experiment_review/README.md)
to qualify a comparison and the [research report task](../../../../../tasks/research_report_task/README.md)
to assemble cross-checked claims. In this example, the
[sealed source handoff](../../../../../handoffs/muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md)
includes aggregate output from public InferenceX C40 and C58 runs and its
original replay, schema and verification logic. The chart is a presentation
of that evidence. It preserves the operating-point comparison scope and
the original quality status.

Use the original run artifact to check its regime before publishing.
C40 and C58 report 48,417.83903 and 57,685.76332 AgentX total tok/s/GPU.
Their +19.14% difference describes the two operating points. They use
different concurrency and some serving overrides. Review the original
handoff for latency, interactivity and context before choosing either
point for SLO-bound serving.

## Render and publish a Web handoff

Set `WIKI_WORKSPACE` to an existing directory on your artifact filesystem
outside `agent_sys`. Use a Python environment with Agent System dependencies.
From the Infera checkout, replay the original review evidence, export the
presentation package and run its program leaf.

```bash
wiki="$PWD/agent_sys/inference_wiki"
: "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}"
export TMPDIR="$WIKI_WORKSPACE/tmp"
mkdir -p "$TMPDIR"

source_handoff="$wiki/handoffs/muse-spark-open/pdx-muse-tp4-c58-public-sweep/content"
"$source_handoff/items/command"

astk="$PWD/agent_sys/tools/skill/lib/astk.py"
package=$(python3 "$wiki/utils/export_package.py" di_web_report "${WIKI_WORKSPACE:?set a dedicated workspace outside agent_sys}/di_web_report")
run="$WIKI_WORKSPACE/muse-web-report"
python3 "$astk" run-init --run "$run" --package "${package:?export the task first}"
python3 "$astk" prepare --run "$run" --leaf render_report
python3 "$astk" run-program --run "$run" --leaf render_report
python3 "$astk" finish --run "$run" --leaf render_report
python3 "$astk" closure --run "$run"
```

Open the resulting `items/result/report.html`, alongside the exact
evidence input and validated CSV projection. The Web task's gate
verifies the source bytes and re-renders the presentation. The source
handoff separately verifies schema, provenance fields and arithmetic.
For a new serving optimization, use source-authorized JSON and review the HTML
data, labels and source URLs before distribution.
