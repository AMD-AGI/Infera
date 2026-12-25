---
name: infera-agent-sys
description: Use at the start of any task on large-model (LLM) deployment, serving or performance — sglang, vllm, ATOM, Infera, InferenceX, e2e optimisation, kernels and 算子 optimisation (Hyperloom Forge, KernelForge, AKLR, forge-loop, GEAK, Magpie, Triton, aiter, GEMM, attention, MoE), profiling and traces (TraceLens, rocprof), bench and load tests, agentic workloads, PD disaggregation, KV cache, speculative decoding, quantization (FP8/FP4), MI300X/MI355X — or anything that names agent_sys, a task package or a handoff. 大模型部署 / 推理服务 / 性能优化 / 算子优化 / 压测 / profiling / 加速比. Entry point of the infera agent_sys skills. Consults the public Inference Wiki first, then permitted private knowledge as supplemental evidence, and routes the work. Respects explicit mode (engages only when agent_sys is named). Skip for a trivial factual question.
metadata:
  explicit_description: Use ONLY when the user explicitly names agent_sys (agent_sys, agent-sys, agentsys, infera agent sys, /infera-agent-sys) — e.g. use agent_sys to deploy, optimise or profile a model, find an agent_sys task or handoff. The user set explicit mode - do not use this skill for LLM deployment, performance, kernel or profiling requests that do not name agent_sys. Entry point of the infera agent_sys skills. Consults the public Inference Wiki first, then permitted private knowledge as supplemental evidence, and routes the work.
---

# infera-agent-sys — entry point

The public Inference Wiki organizes reusable **Tasks**, **Workflows**,
qualified **Handoffs** and a shared **Graph** linking causes, diagnostics and
solutions. It is the primary knowledge source. The team's optional private
Knowledge repository supplies additional, sometimes informal, experimental
knowledge, subject to the project and main-session policy. Consult the
sources before work starts and offer to capture new knowledge when it ends.

```bash
SKILL_ROOT="$(realpath "${CLAUDE_SKILL_DIR}/..")"
ASTK="$SKILL_ROOT/lib/astk.py"     # executable; one word, so `$ASTK cmd` works in bash and zsh
WIKI="$SKILL_ROOT/../../inference_wiki"
```

## 0. Should this skill engage at all?

```bash
$ASTK mode --prompt-file - <<'PROMPT'          # exit 0 = engage, 1 = step aside
<the user's request, verbatim>
PROMPT
```

Exit 1 (outside the domain, or explicit mode and agent_sys not named), or a
trivial question (a flag's meaning, a one-line fact): stop here and do the
work normally, without mentioning this skill. Any other exit code means astk
itself is broken: tell the user in one line (quote the error;
`sh $SKILL_ROOT/../../install.sh --check` diagnoses an install), then go on with
step 1 as far as it works.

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

Invoke `agent-sys-prior-work` (Skill tool) with the user's request and the
effective policy, stating that this entry skill invoked it. It reviews the
Wiki and local items first. When private knowledge is enabled and configured,
it also checks the private repository for supplementary evidence, even
when the Wiki already has a matching entry. With no configured repository,
it offers setup once if permitted. Show its report before routing the work.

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
4. If this is an active o11y main session, invoke `agent-sys-o11y-writer` and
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
| the user only asked what exists | report, and stop; ask before starting any work |
| prior work shows little headroom (e.g. a measured ~1.0x) | measure the real opportunity first (profile the actual workload) and report before spending GPU hours |
| **End-to-end decode kernel optimization** — identify expensive decode units in a serving workload, build qualified worksets, optimize operators and verify the resulting stack | use `$WIKI/workflows/decode-kernel-optimization/README.md` and its Forge and AKLR tasks where applicable |
| **kernel optimization with Forge / Hyperloom / AKLR** — prepare, run, inspect, steer, resume or finish a campaign | use `agent-sys-kernel-forge` (below); preserve a matching task's workset, validators and engine integration |
| a task fits the request | run it with `agent-sys-task-runner` (or follow its readme's STEPS by hand), seeding inputs from fitting handoffs |
| a handoff fits | start from it: its REPRODUCE / `items/command` reproduces the predecessor's result; its notes list the traps |
| nothing fits | do the work directly, using whatever the report said is partially useful |

**`agent-sys-kernel-forge`.** This skill ships beside the entry skill and is
installed by the same installer. Invoke it with the prior-work report and the
matching task/workset or AKLR schema. If it is not listed in this session,
read `$SKILL_ROOT/agent-sys-kernel-forge/SKILL.md` and follow it. It uses the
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

## Modes

`$ASTK mode` shows the settings; `$ASTK mode explicit` (alias `off`) engages
only when the user names agent_sys, and switches to the plugin
`agent-sys-entry-explicit`, whose copies of this skill and `agent-sys-prior-work`
have a description that says so (from the next session); `$ASTK mode auto`
(alias `on`) engages on the domain keywords (default); `$ASTK mode
--ask-remote yes` offers private-repository setup again when its use is permitted.
The trigger and setup preference are independent of the project/session private
knowledge policy.

## Observability

In an agent_sys o11y fleet, record goals, run starts and ends, results, plans, campaigns and incidents
with the `agent-sys-o11y-writer` skill (tools `ledger_append`, `session_register`);
never edit the run ledger by hand.
