# Render an AgentX throughput evidence handoff

**Tags** `scope:di` `goal:max-tput` `kind:task` `agent_sys_type:task` `main_propose:auxiliary` `stage:all` `model:muse-spark-open` `method:reporting` `method:reproduction`

## Purpose

Render one checked Muse sweep as a portable HTML report with source tables, a plotted operating point and a repeatable generator.

## Inputs and prerequisites

The program consumes the reviewed public sweep bundled in the package. Use Python 3 in the Agent System control environment and a dedicated output directory. It uses no model, server or GPU.

## Procedure

From the Infera checkout, choose an owned workspace outside the checkout
and execute the report through the native program-leaf entry point.

```sh
wiki="$PWD/agent_sys/inference_wiki"
astk="$PWD/agent_sys/tools/skill/lib/astk.py"
: "${WIKI_WORKSPACE:?set the owned artifact workspace}"
package=$(python3 "$wiki/utils/export_package.py" di_web_report "$WIKI_WORKSPACE/di_web_report")
run="$WIKI_WORKSPACE/report-run"
python3 "$astk" inspect "$package"
python3 "$astk" run-init --run "$run" --package "$package"
python3 "$astk" prepare --run "$run" --leaf render_report
python3 "$astk" run-program --run "$run" --leaf render_report
python3 "$astk" finish --run "$run" --leaf render_report
python3 "$astk" closure --run "$run"
```

The [validated report Handoff](../../handoffs/muse-spark-open/muse-web-report/README.md)
shows the output, its reproduction script and the original validator result.

## Outputs and validation

The `web_report` handoff contains HTML, the source sweep, structured evidence, environment metadata and a standalone reproduction command. Its validator checks the source comparison and regenerates the HTML and summary before accepting the report.

## Examples and handoffs

- [Muse Web report handoff](../../handoffs/muse-spark-open/muse-web-report/README.md). Complete CPU-generated report content, source data, reproduction script and native validator result.
- [Muse public sweep](../../handoffs/muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md). The evidence handoff supplies the numbers and is reviewed separately.

## Similar tasks

- [Research report](../research_report_task/README.md) when claims and citations still need to be researched.

## Related tasks

- [AgentX experiment review](../agentx_experiment_review/README.md) validates the data and comparison before publication.

## References

[Task graph template](main.yaml.in) · [Report and validator template](steps/report.yaml.in) · [Rendering implementation](assets/render_report.task/entry.sh).
