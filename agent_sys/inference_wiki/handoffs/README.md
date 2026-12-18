# Handoffs and examples

Every canonical entry is the observed output of an execution, or an original
source packup containing several recorded experiences. Its primary evidence
contains the original inputs, results, commands and limitations. The
producing Task is linked when known.

Browse the complete [generated Handoff index](INDEX.md), grouped by the
recorded model context. Use the [model casebooks](by-model/README.md) for
navigation and the [Task catalog](../tasks/README.md) for reusable
procedures. Multiple tasks can reuse the same Handoff.

The canonical layout is `handoffs/<model>/<id>/README.md`. Resolve stable
IDs from any Infera checkout:

```sh
python3 agent_sys/inference_wiki/utils/route.py handoff dcp-pack-fix
python3 agent_sys/inference_wiki/utils/find.py agent_sys_type:handoff model:muse-spark-open
```

Historical references use `handoff:<id>`, `pdx:<id>` or a standalone
`pdx-<id>` name. Use the canonical lookup and follow the primary-evidence
link. The former PD `tools` Handoff is indexed as `misc`. Historical
payloads retain their source identifiers, scopes and experiment conditions.

Use the [Handoff template](../templates/handoff.md) and the
[maintenance protocol](../MAINTENANCE.md) when adding evidence.
