# Find a Wiki decision, path, or example

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:auxiliary` `stage:all` `method:retrieval`

## Purpose

Find a decision and its evidence from the observed role, pressure, trace or queue symptom. Read rejected and neutral trials before choosing a discriminator.

## Inputs and prerequisites

An Infera checkout and the current Wiki. Determine at least one symptom, role, or model tag.

## Procedure

Use `utils/find.py` for evidence tags, `utils/route.py` for decisions and `utils/paths.py` for historical optimization attempts. Run them under `agent_sys/inference_wiki/` or pass their repository-relative paths from the checkout root.

## Outputs and validation

The commands point at canonical pages and supporting evidence. Transfer a path only after checking its applicability and evidence confidence.

## Examples and handoffs

**Simple tool**. Lookup commands report links to existing evidence. A reader can use the [GLM-5.2 case study](../../handoffs/glm52-case-study/README.md) or [DeepSeek C320 workflow](../../workflows/dsv41-c320-decode-kernels/README.md) as representative starting points.

## Similar tasks

[Research report](../research_report_task/README.md) fills in missing or conflicting upstream evidence.

## Related tasks

[AgentX experiment review](../agentx_experiment_review/README.md) checks findings before they become reusable evidence.

## References

[Tag reference](../../tags.md) · [Graph navigation](../../graph/README.md).
