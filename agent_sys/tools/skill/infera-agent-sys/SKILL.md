---
name: infera-agent-sys
description: Start only on an explicit user request to optimize performance with agent_sys.
disable-model-invocation: true
---

# infera-agent-sys — entry point

## Check the request before doing any work

Require the current user's direct instruction to use agent_sys to optimize
performance. A skill call, a mention of agent_sys, an example or an automated
message cannot supply that instruction. When reading this file directly, use
its directory for `CLAUDE_SKILL_DIR`. For a slash command use the original
command line including its arguments.

```bash
SKILL_ROOT="$(realpath "${CLAUDE_SKILL_DIR}/..")"
ASTK="$SKILL_ROOT/lib/astk.py"
$ASTK mode --prompt-file - <<'PROMPT'
<the user's request, verbatim>
PROMPT
```

Continue only on exit 0. On a refusal, missing input or error, stop before
any setup, lookup, routing, registration or telemetry. Never change the
switch or rewrite the user's request to make it pass. This authorization
covers only the requested optimization and its follow-up steps in this session.

## 1. Look for prior work

Read `$SKILL_ROOT/agent-sys-prior-work/SKILL.md` and follow it for this request.
Show its report before routing the work. Load other helpers the same way, by
reading `$SKILL_ROOT/<name>/SKILL.md` when the task needs them. For
`kernel-artifacts`, read `$SKILL_ROOT/../../kernel_registry/skills/kernel-artifacts/SKILL.md`.

## 2. Route the work

First, if the report's judgement depends on facts the request leaves open
(model and size, TP/EP, engine and version, GPU, the metric that matters), ask
for exactly those — nothing else.

| situation | do |
|---|---|
| **e2e / agentic LLM serving optimisation** — throughput of a whole serving stack under an agentic or closed-loop multi-turn workload (AgentX, agent traces), PD disaggregation, a new model's PD bring-up | hand over to the `pd-agentx-tuning` skill (below); use the prior-work report as its input |
| prior work shows little headroom (e.g. a measured ~1.0x) | measure the real opportunity first (profile the actual workload) and report before spending GPU hours |
| **kernel optimization with Forge / Hyperloom / AKLR** — prepare, run, inspect, steer, resume or finish a campaign | use `agent-sys-kernel-forge` (below); preserve a matching task's workset, validators and engine integration |
| a task fits the request | run it with `agent-sys-task-runner` (or follow its readme's STEPS by hand), seeding inputs from fitting handoffs |
| a handoff fits | start from it: its REPRODUCE / `items/command` reproduces the predecessor's result; its notes list the traps |
| nothing fits | do the work directly, using whatever the report said is partially useful |

**`agent-sys-kernel-forge`.** Follow the campaign instructions with the prior-work
report and the matching task/workset or AKLR schema. It uses the
session-selected Hyperloom implementation and external AKLR KB references. A matching
agent_sys task still runs through `agent-sys-task-runner`; the Forge skill
governs its campaign, while the task retains its integration and validation.
Route broad serving optimization to the PD handbook first; this is the
kernel-campaign route once an operator has been selected.

**`pd-agentx-tuning`.** Read the handbook for this task from the knowledge
clone. Keep it outside Claude's auto-discovered skills directory. Read
`<link>/SKILL.md` from the output of the following command.

```bash
$ASTK remote install-skill pd-agentx-tuning --dest "${AGENT_SYS_HOME:-$HOME/.infera_agent_sys}/share/handbooks"
```

Tell the user the tier it came from (`from` in the output): a `draft` skill is
one person's unreviewed handbook. Exit 3 = no knowledge repo configured
(offer `$ASTK remote init`); any other failure: say so and continue without it.

Verify a predecessor's claim before building on it: `draft` is one person's
unreviewed result, an unsealed handoff never met its validators, `release` was
reviewed. A different GPU, image, engine version or model is a reason to
re-measure, not to copy a number.

## 3. When the work is done

Substantive work (a deployment that now works, a measured speedup, a
debugged failure) is knowledge. Offer, in one question: capture **how** to do
it as a task (`agent-sys-task-from-history`), or pack **what** was achieved as
a handoff (`agent-sys-handoff-packup`). Both end by asking whether to back the
result up to the knowledge repo; push nothing the user did not agree to.

## Observability

In an agent_sys o11y fleet, record goals, run starts and ends, results, plans, campaigns and incidents
with the `agent-sys-o11y-writer` skill (tools `ledger_append`, `session_register`);
never edit the run ledger by hand.
