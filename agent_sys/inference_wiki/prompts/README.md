# Inference Wiki prompts

**Tags** `scope:di` `goal:max-tput` `kind:prompt` `stage:all` `method:supervision` `method:observability` `method:packup`

## Initialize the workspace and task book

At the start of a substantive optimization, the Agent System entry skill
follows the [intake, research and planning procedure](../workflows/serving-optimization/procedure.md)
and creates an approved, dedicated workspace. The supervisor runs the
initializer from the Infera checkout to merge both prompt templates into that
workspace.

```bash
wiki="$PWD/agent_sys/inference_wiki"
python3 "$wiki/utils/init_optimization.py" "${WIKI_WORKSPACE:?set the existing optimization workspace}"
```

The initializer materializes the [CLAUDE.md requirements](CLAUDE.md) as a
managed block in `CLAUDE.md`. It creates `mission.md` from the [mission template](mission.md)
if absent, or merges the Wiki operating rules into an existing mission.
Existing content outside the marked blocks is preserved, and a changed existing
file is backed up beside it as `<filename>.before-wiki` (with a numeric suffix
if needed). Keep the files and their backups out of commits. In a different
checkout check its ignore rules. Both updates are staged before replacement.
If the second rename fails, review the reported status and backup paths before
retrying. Re-running refreshes the managed content without duplicating it. An exact
existing copy of a template block is adopted in place; any other existing
instructions are retained for the supervisor to reconcile.
Keep project-specific instructions and agreed task data outside those blocks.
The supervisor reads both outputs, fills the mission from the agreed plan,
adds missing agreement fields to a pre-existing mission, and explicitly
identifies any pending measurement. Record the private Knowledge policy and
carry the applicable restriction into the mission and teammate assignments.
Each child gets a mission with its own hypothesis, limits, evidence and
acceptance criteria.

Keep durable operating rules in `CLAUDE.md` and changing scope, budget and
acceptance in `mission.md`. Read the merged instructions in the current
session. Start new Claude Code sessions from the intended workspace, open
`/memory` to verify the loaded instructions, and read the mission on startup
and after resuming or compacting. For a custom launcher supporting additional
system instructions, carry the durable rules into that launcher's system-prompt
extension and keep the same rules in `CLAUDE.md`. [Claude Code project memory](https://code.claude.com/docs/en/memory)

## Effort and delegation

For a serving optimization effort, ask the user to enable the highest supported reasoning effort and ultracode within the agreed budget. In Claude Code versions that separate the controls, select `/effort max` where the model supports it and turn on workflows with `/effort ultracode`. Check the effective settings. If either is unavailable or disabled, tell the user once that the serving optimization may explore fewer hypotheses or use less independent verification, then record the settings and adjust the plan within the agreed budget. Use the [two-request smoke during iteration](../workflows/reference/validation.md), with strict checks at milestones and final release. [Claude Code model and effort settings](https://code.claude.com/docs/en/model-config#adjust-effort-level) · [Claude Code dynamic workflows](https://code.claude.com/docs/en/workflows)

The main agent owns intake, user communication, prioritization, resource assignments, reconciliation and acceptance. Delegate each bounded research, deployment, benchmark, profiling or KernelForge task to a teammate. Give each teammate its own workspace or writable lane and explicit GPU, port or scheduler assignments. Ask for a work log, run IDs, expected evidence, cleanup record and a verdict. When o11y is active, register separate Claude Code sessions through its door before using their returned launch environment. See the [o11y writer skill](../../tools/skill/agent-sys-o11y-writer/SKILL.md).

## Refresh the mission every 20 minutes

The O11y trigger activates for a main session on the first Agent System skill
use unless explicitly vetoed, or on startup with `AGENT_SYS_O11Y=true`.
The fleet is pinned to the running session. Before configuring it, invoke
`agent-sys-o11y-writer` and call `fleet_status`; confirm this is the intended
main session and use the returned `fleet_dir`. For a new dedicated main
session, set `AGENT_SYS_O11Y_FLEET_DIR` to its approved fleet directory at
launch. Respect an explicit opt-out, and do not substitute a different fleet
root for the current session's pin.

The trigger config is `<fleet_dir>/config/trigger.json`. Use the
`/as_o11y-cfg-trigger` configuration form or read and merge the relevant
fields into this exact file. Omitted keys take schema defaults. Preserve all
unrelated settings, including the configured packup cadence and any custom
prompt instructions. If the current document is invalid, reconcile it before
editing it. Set `task_book` to the absolute path of the initialized and filled
`mission.md` in the optimization workspace. Set `kick.interval_s` to 1200
(the default is 1800). These are the required settings, with an example for
new or default reminder templates. Replace the example path with the exact
mission path and integrate the mission-read instruction into any custom kick
or packup templates.

```json
{
  "v": 1,
  "task_book": "/path/to/optimization-workspace/mission.md",
  "kick": {
    "interval_s": 1200,
    "template": "Read {task_book} from disk. Check the work against its goal, constraints and budget. Refresh the run ledger, plans, best result, campaigns and machine ownership with {ledger_tool}. Ask each child to read its own mission and update its records: {children}."
  },
  "packup": {
    "template": "Read {task_book} from disk and check scope and budget. Use experiment-result-packup for the experiments since the last packup, or agent-sys-handoff-packup if that skill is unavailable or the result must become a validated handoff. Reconcile the ledger, including machines and campaign progress, with {ledger_tool}. Relay the mission check and packup requirement to the children: {children}."
  }
}
```

The trigger resolves a relative `task_book` against the main session's pinned
launch directory. Using the absolute mission path keeps the native Workflow
and O11y aligned despite shell directory changes. A scheduled packup replaces
a kick. The trigger substitutes the resolved path into the reminder prompt.
The receiving agent must read the file from disk. O11y also uses this setting
in its extraction job: when the book changes, the job reads and hashes up to
60,000 bytes of its contents and extracts the task record into the ledger
when successful. Keep the current task goal and agreement near the top. This
keeps the ledger's task projection tied to the same book. Do not put
credentials into the mission.

Check the stored path and configured cadence in `/as_o11y-all` and inspect a
rendered reminder to confirm it points to the correct file. O11y sanitizes
and limits path text to 200 characters in automated prompts, so use a compact path composed of
portable characters and avoid spaces in an O11y task-book path where possible.
Follow the exact mission path recorded at startup if the reminder cannot
represent it. The trigger reloads updated config and retains the previous valid
config on an invalid update. Busy or unavailable sessions can defer or miss a
scheduled prompt. If the trigger is unavailable, have the supervisor read the
mission and check the run record on a 20-minute cadence and at each resume,
recording missed checks. Use the writer tools for the ledger when available.
[o11y operations](../../o11y/README.md) · [Trigger config schema](../../o11y/protocol/schemas/config.trigger.v1.schema.json)
