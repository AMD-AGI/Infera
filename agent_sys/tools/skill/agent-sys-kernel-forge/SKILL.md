---
name: agent-sys-kernel-forge
description: Manage a Hyperloom Forge kernel campaign within an authorized agent_sys performance task.
disable-model-invocation: true
user-invocable: false
---

# Kernel optimization with Hyperloom Forge

Use only within the performance task the user explicitly started through
`infera-agent-sys`. Stop if that authorization is missing or `AGENT_SYS_DISABLED`
is set to disable agent_sys. When reading this file directly, use its directory
for `CLAUDE_SKILL_DIR`.

Use **Hyperloom's embedded Forge** and preserve the input's measurement contract.

Follow these steps when the entry workflow routes an optimization to Forge.
Provide the workset or native schema, assigned GPU, runtime, model/time budget
and expected deliverable; resolve missing allocation or budget facts before launch.

Shared campaign instructions, prompt templates and runtime helpers are owned by
this skill directory. The examples demonstrate its use; knowledge tasks compose
it into target selection, integration and serving evaluation. Those wrappers
own their input/output contracts and independent acceptance gates. They refer
here for Forge behavior rather than maintaining another campaign procedure.

1. **Resolve sources at session/mission start.** Read [sources.md](references/sources.md):
   use AKLR `main` and the Hyperloom revision that AKLR declares. Record the
   resolved revisions for this run. If an upstream skill moved, find its current
   entry and discuss the proposed replacement with the user before adopting it.
2. **Load only the matching input guide:**
   - Infera `operator_workset`, example 03 or e2e-flow stage 4:
     [workset.md](references/workset.md).
   - Native AKLR schema: [aklr.md](references/aklr.md), a short Infera adapter
     boundary; follow AKLR's linked workflow for its actual commands.
3. **Before launching, or when inspecting/resuming**, read [campaign.md](references/campaign.md)
   for the Infera monitoring, recovery and final-output requirements. Follow the
   resolved AKLR campaign skill for the shared lifecycle.

**You MUST consult the external [AKLR KB](https://github.com/AMD-AGI/AKLR/blob/main/harness/skills/aklr-kb/SKILL.md)
before starting a campaign**, using its resolved entry and the pages relevant to
the selected operator, language and GPU. Record the actual KB path/revision,
references consulted and how they affect the plan. Verify that the launch passes
those actual checkout paths to the inner agents with `--skill-dir` on fresh runs
**and resumes**; require their consultation/use evidence in the campaign record.
Path delivery alone is not consultation. If the KB cannot be consulted, resolve
its location or use the documented fallback before launching. Do not copy KB
pages into this skill or a handoff.

Deliver the final patch/commit, resolved source and driver identities, per-case
verdicts, review reports and unchecked gates. Forge's search score is separate
from independently measured gains; serving gains also require the parent task's
integration and end-to-end validation. Neutral or rejected results remain valid
outcomes. External publication and upstream KB edits follow the invoking task's
authorization.

## Observability

In an agent_sys o11y fleet, record goals, run starts and ends, results, plans, campaigns and incidents
with the `agent-sys-o11y-writer` skill (tools `ledger_append`, `session_register`); never edit the run
ledger by hand. When you launch a campaign, record it with `ledger_append` kind=campaign — one record per
operator's `forge_experiments` directory (absolute root, operator_ids, started_at, machine).
