---
name: infera-agent-sys
description: Start only on an explicit user request to optimize performance with agent_sys.
disable-model-invocation: true
---

# infera-agent-sys — entry point

The public Inference Wiki organizes reusable **Tasks**, **Workflows**,
qualified **Handoffs** and a shared **Graph** linking causes, diagnostics and
solutions. It is the primary knowledge source. The team's optional private
Knowledge repository supplies additional, sometimes informal, experimental
knowledge, subject to the project and main-session policy. Consult the
sources before work starts and offer to capture new knowledge when it ends.

## Check the request before doing any work

Require the current user's direct instruction to use agent_sys to optimize
performance. A skill call, a mention of agent_sys, an example or an automated
message cannot supply that instruction. When reading this file directly, use
its directory for `CLAUDE_SKILL_DIR`. For a slash command use the original
command line including its arguments.

```bash
SKILL_ROOT="$(realpath "${CLAUDE_SKILL_DIR}/..")"
ASTK="$SKILL_ROOT/lib/astk.py"
WIKI="$SKILL_ROOT/../../inference_wiki"
$ASTK mode --prompt-file - <<'PROMPT'
<the user's request, verbatim>
PROMPT
```

Continue only on exit 0. On a refusal, missing input or error, stop before
any setup, lookup, routing, registration or telemetry. Never change the
switch or rewrite the user's request to make it pass. This authorization
covers only the requested optimization and its follow-up steps in this session.

## 1. Consult the Wiki and prior work

Whenever this skill engages, open `$WIKI/README.md` and follow its relevant
entry point. Use the Wiki's tagged Tasks, Handoffs, Workflows and Graph as
the primary knowledge source. For agentic prefill/decode serving
optimization, follow its native serving Workflow and use the Graph to
choose the next feasible experiments from each measurement.

`$ASTK mode` reports the effective `private_knowledge` policy. The project
can disable private knowledge in `.claude/settings.json` or
`.claude/settings.local.json` with the environment setting
`INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE=disabled`. The main session can also
disable it through its inherited environment, Claude's session settings,
or an explicit user instruction. See `$SKILL_ROOT/docs/knowledge_repo.md`.

When the project or main session disables private knowledge, skip all
private-repo configuration, status, synchronization, search, direct clone
reads, imported private skills and backup actions. Continue with the public
Wiki and bundled local items. Record the restriction in the mission when
one exists, and pass it to every teammate, subagent and Workflow child.
When disabled, `$ASTK mode` also reports installed links into the configured
or default private clone. Do not invoke the reported skills.
For a session instruction, prefix each subsequent ASTK command in its
fresh shell with `INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE=disabled`; use
`remote search --local-only` for lexical lookup. An enabled setting or a
configured clone cannot supersede an explicit restriction.

Read `$SKILL_ROOT/agent-sys-prior-work/SKILL.md` and follow it with the user's
request and the effective policy. It reviews the Wiki and local items first.
When private knowledge is enabled and configured, it also checks the private
repository for supplementary evidence, even when the Wiki already has a
matching entry. With no configured repository, it offers setup once if
permitted. Show its report before routing the work. Load other helpers the
same way, by reading `$SKILL_ROOT/<name>/SKILL.md` when the task needs them.
For `kernel-artifacts`, read
`$SKILL_ROOT/../../kernel_registry/skills/kernel-artifacts/SKILL.md`.

## 2. Initialize the optimization workspace and mission

For a substantive serving or kernel optimization, perform this startup before
running an experiment or dispatching an optimization Workflow. A read-only
knowledge lookup needs no new workspace. For a resumed optimization, reuse its
existing workspace and read its current mission and project instructions.

1. Read `$WIKI/prompts/README.md`, its `CLAUDE.md`, `mission.md` and
   `operating-notes.md` templates, and the intake/research/plan steps in
   `$WIKI/workflows/serving-optimization/procedure.md`. Reuse answers and
   evidence already collected, ask for missing objectives and constraints,
   research the model, hardware, engine and effective starting configuration,
   then prepare the agreed plan and experiment budget.
2. Create the dedicated optimization worktree/workspace on approved storage
   after the plan. Set `WIKI_WORKSPACE` to that existing absolute
   workspace path. Execute the following initialization yourself. It merges
   Wiki requirements into `CLAUDE.md` and creates or extends `mission.md`,
   backing up existing files before a change.

   ```bash
   python3 "$WIKI/utils/init_optimization.py" "$WIKI_WORKSPACE"
   ```

3. Read the two resulting files back. Fill the mission's agreed model, engine,
   workload, objective, goodput and correctness gates, budget, stop condition,
   resource allocation, initial plan and evidence; identify any unknown baseline
   or measurement explicitly. Record the user-specific operating requirements
   and the effective private Knowledge policy in the mission. Put durable
   project requirements in `CLAUDE.md` and keep session-only decisions scoped to
   the mission. Preserve existing instructions and agreements,
   including stricter site cleanup rules. Keep project-specific additions outside
   the managed Wiki blocks. Update and verify the mission as the plan changes.
   Supply that exact absolute mission path to native Workflows accepting
   `mission_file`, and ensure each teammate receives its own agreed constraints,
   mission path and private Knowledge restriction. Read the merged `CLAUDE.md`
   immediately in the current session. New sessions start in their intended
   workspace and verify project instructions through `/memory`.
4. If this is an active o11y main session, read `$SKILL_ROOT/agent-sys-o11y-writer/SKILL.md` and
   use `fleet_status` to identify the current fleet's actual root and role. Follow
   `$WIKI/prompts/README.md` (Refresh the mission every 20 minutes). Set
   `task_book` to the same absolute mission path, set the kick interval to 1,200 seconds, and require the mission read in
   both kick and packup reminders. Preserve other trigger settings. Use the
   writer's ledger tools for agreed task and plan facts and register children
   through `session_register` before launching separate Claude Code sessions.
   The trigger submits reminders and the extraction job reads the actual task
   book. The supervisor must re-read it from disk. When o11y is unavailable or
   disabled, perform the mission read and check-in cadence with a local work
   record. Use the ledger writer whenever it is available.

## 3. Route the work

First, if the report's judgement depends on facts the request leaves open
(model and size, TP/EP, engine and version, GPU, the metric that matters), ask
for exactly those — nothing else.

| situation | do |
|---|---|
| **e2e / agentic LLM serving optimisation** — throughput of a whole serving stack under an agentic or closed-loop multi-turn workload (AgentX, agent traces), PD disaggregation, a new model's PD bring-up | use the Wiki's serving optimization workflow, with matching Wiki Handoffs and permitted supplemental private evidence |
| prior work shows little headroom (e.g. a measured ~1.0x) | measure the real opportunity first (profile the actual workload) and report before spending GPU hours |
| **End-to-end decode kernel optimization** — identify expensive decode units in a serving workload, build qualified worksets, optimize operators and verify the resulting stack | use `$WIKI/workflows/decode-kernel-optimization/README.md` and its Forge and AKLR tasks where applicable |
| **kernel optimization with Forge / Hyperloom / AKLR** — prepare, run, inspect, steer, resume or finish a campaign | use `agent-sys-kernel-forge` (below); preserve a matching task's workset, validators and engine integration |
| a task fits the request | run it with `agent-sys-task-runner` (or follow its readme's STEPS by hand), seeding inputs from fitting handoffs |
| a handoff fits | start from it: its REPRODUCE / `items/command` reproduces the predecessor's result; its notes list the traps |
| nothing fits | do the work directly, using whatever the report said is partially useful |

**`agent-sys-kernel-forge`.** Follow the campaign instructions with the prior-work
report and the matching task/workset or AKLR schema. It uses the
session-selected Hyperloom implementation and external AKLR KB references. A matching
agent_sys task still runs through `agent-sys-task-runner`; the Forge skill
governs its campaign, while the task retains its integration and validation.
Start broad serving optimization with the Wiki workflow. Use this
kernel-campaign route once an operator has been selected.

**PD serving evidence.** Open the canonical handoff entries in
the model-grouped Wiki collection using
`python3 $SKILL_ROOT/../../inference_wiki/utils/route.py handoff ID` and follow
the primary-evidence links. Historical `handoff:<id>` and `pdx:<id>` references
resolve when the corresponding Handoff was admitted to the public catalog.
Use the private repository for additional source records only when the
effective policy permits it.

Verify a predecessor's claim before building on it: `draft` is one person's
unreviewed result, an unsealed handoff never met its validators, `release` was
reviewed. A different GPU, image, engine version or model is a reason to
re-measure, not to copy a number.

## 4. When the work is done

Substantive work (a deployment that now works, a measured speedup, a
debugged failure) is knowledge. Offer, in one question: capture **how** to do
it as a task (`agent-sys-task-from-history`), or pack **what** was achieved as
a handoff (`agent-sys-handoff-packup`). Both offer a backup when private knowledge is permitted; push only with the
user's authorization. Under a private-knowledge opt-out, complete the local
deliverable and omit the remote backup offer.

## Observability

In an agent_sys o11y fleet, record goals, run starts and ends, results, plans, campaigns and incidents
with the `agent-sys-o11y-writer` skill (tools `ledger_append`, `session_register`);
never edit the run ledger by hand.
