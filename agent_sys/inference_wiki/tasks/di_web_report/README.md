# Render an AgentX throughput evidence handoff

**Tags** `scope:di` `goal:max-tput` `kind:task` `agent_sys_type:task` `main_propose:auxiliary` `stage:all` `model:muse-spark-open` `method:reporting` `method:reproduction`

## Purpose

Render one checked Muse sweep as a portable HTML report with source tables, a plotted operating point and a repeatable generator.

## Inputs and prerequisites

The program consumes the reviewed public sweep bundled in the package. Use Python 3 in the Agent System control environment and a dedicated output directory. It uses no model, server or GPU.

## Procedure

Export and inspect the package, then run `render_report` through the [task runner](../../../tools/skill/agent-sys-task-runner/SKILL.md). The [worked report example](../../handoffs/by-model/muse-spark-open/web-report.md) gives the full Docker, rendering and handoff check commands.

## Outputs and validation

The `web_report` handoff contains HTML, the source sweep, structured evidence, environment metadata and a standalone reproduction command. Its validator checks the source comparison and regenerates the HTML and summary before accepting the report.

## Examples and handoffs

- [Muse public sweep](../../handoffs/pdx-muse-tp4-c58-public-sweep/README.md). The evidence handoff supplies the numbers and is reviewed separately.
- [Muse Spark Open web report procedure](../../handoffs/by-model/muse-spark-open/web-report.md). Generate and inspect the resulting handoff and report.

## Similar tasks

- [Research report](../research_report_task/README.md) when claims and citations still need to be researched.

## Related tasks

- [AgentX experiment review](../agentx_experiment_review/README.md) validates the data and comparison before publication.

## References

[Task graph template](main.yaml.in) · [Report and validator template](steps/report.yaml.in) · [Rendering implementation](assets/render_report.task/entry.sh).
