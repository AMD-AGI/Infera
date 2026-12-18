# Find reusable diagnostic Tasks, candidate solutions and examples

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:auxiliary` `stage:all` `method:retrieval`

## Purpose

Retrieve relevant diagnostic Tasks and the relationships linking possible
causes to executable optimization solutions. Include their evidence, prior
experience ratings and applicability.

## Inputs and prerequisites

An Infera checkout with the Wiki, observations, known deployment/workload
scope and possible cause descriptions or IDs.

## Procedure

From the Infera checkout:

```sh
wiki=agent_sys/inference_wiki
python3 "$wiki/utils/route.py" diagnostics --tag stage:d
python3 "$wiki/utils/route.py" candidates --cause "$CAUSE" --tag stage:d
python3 "$wiki/utils/route.py" show "$RELATIONSHIP_ID"
```

Choose filters supported by the actual context; repeat lookup for multiple
candidate causes and relax filters or use related diagnostics when the
cause remains open. Open the linked Task and its Handoffs and consider
its implementation parameters, expected effect, verification, pitfalls,
separate experience ratings and evidence status. Use the generated reverse
lookups for discovery. Use `utils/find.py` for canonical entries by tags.

## Outputs and validation

Return canonical diagnostic, optimization and Handoff references plus
the selected relationship IDs and their evidence scope. Record missing
observations and other candidate links when the result is inconclusive.
A retrieved relationship remains a candidate until its applicability and
supporting diagnostics are established in the actual deployment.

## Examples and handoffs

**Simple tool**. Lookup commands report links to existing evidence. The
[GLM-5.2 case study](../../handoffs/glm-5-2/glm52-case-study/README.md) and
[DeepSeek C320 workflow](../../workflows/dsv41-c320-decode-kernels/README.md)
are representative entry points.

## Similar tasks

[Research report](../research_report_task/README.md) fills in missing
or conflicting upstream evidence.

## Related tasks

[Trace analysis](../trace-analysis/README.md), [queue residence](../queue-residence/README.md)
and [AgentX experiment review](../agentx_experiment_review/README.md).

## References

[Tag reference](../../tags.md) · [Graph navigation](../../graph/README.md).
