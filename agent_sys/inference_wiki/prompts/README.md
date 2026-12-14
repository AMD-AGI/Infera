# Inference Wiki prompts

**Tags** `scope:di` `goal:max-tput` `kind:prompt` `stage:all` `method:supervision` `method:observability` `method:packup`

Use the [startup workflow](../workflows/serving-optimization/procedure.md) to gather constraints and research the starting point. Then create the optimization workspace on an approved filesystem, back up existing instruction files and merge the [CLAUDE.md template](CLAUDE.md) into the local instructions. Fill in the [mission template](mission.md) from the agreed plan. Each child gets a mission with its own hypothesis, limits, evidence and acceptance criteria.

Keep durable operating rules in `CLAUDE.md` and changing scope, budget and acceptance in `mission.md`. Start Claude Code from the optimization working directory, open `/memory` to verify that it loaded the intended instructions, and read the mission on startup and after resuming or compacting. For a custom launcher that accepts additional system instructions, carry the durable rules into that launcher's system-prompt extension and keep the same rules in `CLAUDE.md`. Projects can use the documented `@path` import. [Claude Code project memory](https://code.claude.com/docs/en/memory)

## Effort and delegation

For a serving optimization effort, ask the user to enable the highest supported reasoning effort and ultracode within the agreed budget. In Claude Code versions that separate the controls, select `/effort max` where the model supports it and turn on workflows with `/effort ultracode`. Check the effective settings. If either is unavailable or disabled, tell the user once that the serving optimization may explore fewer hypotheses or use less independent verification, then record the settings and adjust the plan within the agreed budget. Use the [two-request smoke during iteration](../workflows/reference/validation.md), with strict checks at milestones and final release. [Claude Code model and effort settings](https://code.claude.com/docs/en/model-config#adjust-effort-level) · [Claude Code dynamic workflows](https://code.claude.com/docs/en/workflows)

The main agent owns intake, user communication, prioritization, resource assignments, reconciliation and acceptance. Delegate each bounded research, deployment, benchmark, profiling or KernelForge task to a teammate. Give each teammate its own workspace or writable lane and explicit GPU, port or scheduler assignments. Ask for a work log, run IDs, expected evidence, cleanup record and a verdict. Register separate Claude Code sessions through the o11y door before you use their returned launch environment. See the [o11y writer skill](../../tools/skill/agent-sys-o11y-writer/SKILL.md).

## Refresh the mission every 20 minutes

Launch the main session with `AGENT_SYS_O11Y=true`. With an explicit, dedicated `AGENT_SYS_O11Y_FLEET_DIR`, the trigger config lives at `$AGENT_SYS_O11Y_FLEET_DIR/config/trigger.json`. Use `/as_o11y-cfg-trigger` or merge the desired keys into that fleet's config. Preserve its other settings. The default kick interval is 30 minutes, so set it explicitly.

A scheduled packup replaces a kick. Include the mission read in both prompts. The trigger submits a reminder with the resolved file path. The receiving agent reads the file and checks the active work against it. This reloads the current mission without depending on its earlier text in context.

```json
{
  "v": 1,
  "task_book": "mission.md",
  "kick": {
    "interval_s": 1200,
    "template": "Read {task_book} from disk. Check the work against its goal, constraints and budget. Record changes with {ledger_tool}. Ask each child to read its own mission and update its records: {children}."
  },
  "packup": {
    "template": "Read {task_book} from disk and check scope and budget. Use experiment-result-packup for new milestones or agent-sys-handoff-packup for validated handoffs. Reconcile records with {ledger_tool}. Relay the mission check and packup to the children: {children}."
  }
}
```

Check the configured cadence in `/as_o11y-all`. Busy or unavailable sessions can defer or miss a scheduled prompt. If the trigger is unavailable, have the supervisor issue the same mission read and ledger check on a 20-minute cadence and at each resume, recording any missed checks. [o11y operations](../../o11y/README.md) · [Trigger config schema](../../o11y/protocol/schemas/config.trigger.v1.schema.json)
