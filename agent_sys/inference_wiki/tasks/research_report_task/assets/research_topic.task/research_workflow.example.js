export const meta = {
  name: 'skills-research',
  description: 'Map agent_sys task/handoff/validator/closure/package semantics and Claude Code skill+workflow facts for three new skills',
  phases: [{ title: 'Read' }, { title: 'Critic' }],
}
const ROOT = '<agent_sys-checkout-root>'
const CTX = `Context: we will write three Claude Code skills under ${ROOT}/tools/skill/:
(1) task-from-history: turn part/all of Claude's past work (conversation history) into ONE (or few) agent_sys task(s) with handoff + simple, well-calibrated validators;
(2) handoff-packup: package Claude's work on a task into an agent_sys handoff (complete + reproducible, not oversized), similar to the user's experiment-result-packup skill;
(3) task-runner: read/understand an agent_sys task or task package and execute it directly inside Claude Code (no agent_sys runtime), using Workflow (ultracode) to mirror the task graph, while enforcing the validators/closure so the produced handoff can be reused by agent_sys.
This is READ-ONLY research. Do not modify any file. Never delete anything. Report facts with file:line citations; separate what you read (first-hand) from inference. Be precise and complete — the report is what the designer will rely on.`

const READERS = [
  { key: 'task-format', prompt: `${CTX}
Your area: the agent_sys TASK DEFINITION format, as a user authors it. Read ${ROOT}/docs/spec.md, docs/design.md, docs/interfaces.md, README.md, spec_loader/ (loader + schema), and the authored examples examples/01_hello_world, 02a, 02b, 03 (main.yaml, shared.yaml, steps/*). Produce: the full schema of a task (every key, required/optional, semantics), how steps/agents are declared (program agent vs AI agent: prompt, tools, model, budget...), inputs/outputs, how shared.yaml works, variables/templating, how a task references another task (subgraph / package), and a minimal valid example verbatim. Also list the CLI commands to validate/load/run a task (and dry-run / static check if any).` },
  { key: 'handoff', prompt: `${CTX}
Your area: HANDOFF. Read ${ROOT}/handoff/ (README, all modules), docs mentions, and how handoffs are declared in task yaml and produced/consumed at runtime (grep the agent/ and task_graph/ code). Produce: the on-disk layout of a handoff, required files/manifest fields, digest/containment rules, size limits if any, how a downstream task consumes an upstream handoff, how an externally-produced handoff (e.g. written by plain Claude Code) could be imported/reused by agent_sys, and verbatim examples from examples/ (e.g. 02a/02b/03 and e2e-flow).` },
  { key: 'validator-closure', prompt: `${CTX}
Your area: VALIDATORS and CLOSURE. Read ${ROOT}/validator/ and ${ROOT}/closure/ (README, docs, model, protocols, check, registry), and how tasks declare validators/closure. Produce: validator kinds (builtin, script, AI judge?), their declaration syntax, inputs/outputs/exit-code conventions, how failures/retries work, what closure means and how it's checked, and a catalogue of existing validators in examples (cite paths) with a note on which ones are lenient vs strict, and any documented guidance about calibration (avoid rejecting reasonable results). Also: can validators be run standalone, outside the runtime (CLI / python entry)? Give exact commands.` },
  { key: 'packages-e2e', prompt: `${CTX}
Your area: TASK PACKAGES and multi-task graphs. Read ${ROOT}/examples/llm_e2e_performance_optimization/ (README, e2e-flow/: *.task dirs, steps yaml, assets/lib, schemas) and task_graph/. Produce: what a "task package" is (layout, manifest, how tasks are wired: dependencies, handoff passing, stages m1..m5), how the runtime schedules them, how a stage step is executed (program script vs AI agent prompt), the expert knowledge files (knowledge/ dir, prompts) and how they're injected, and the run-directory layout a run leaves behind. Summarise each stage of the e2e-flow in 2-3 lines with its inputs/outputs/validators.` },
  { key: 'runtime', prompt: `${CTX}
Your area: the agent_sys RUNTIME execution semantics, so that Claude Code can imitate it faithfully without running agent_sys. Read ${ROOT}/agent/, cli/, monitor/, env_mgr/ (only as needed), knowledge/. Produce: the lifecycle of running a task (load → env → steps → validators → handoff → closure), how an AI agent step is launched (which CLI/model, prompt assembly, working dir, allowed tools, budgets, retries on validator failure, feedback given to the agent), how program steps run (cwd, env vars provided e.g. WORKDIR/handoff paths), and which env vars/paths a step script expects. List anything that a Claude-Code-only execution would need to emulate (env vars, dirs) with exact names.` },
  { key: 'claude-code', prompt: `${CTX}
Your area: Claude Code facts (first-hand only from local files). (a) Skill format: read existing skills from the operator-approved Claude skills and plugin directories (find SKILL.md files; read 3-4 representative ones incl. any 'skill-creator' or 'writing-skills' guidance) — report frontmatter fields, description-writing conventions, references/ and scripts/ layout, how a repo-local skill is installed (e.g. .claude/skills in the project, symlink into the configured Claude skills directory). (b) Conversation history storage: inspect a sanitized JSONL sample provided for the task (read only the first few records with head and report record types/fields such as type, message.content blocks, tool_use/tool_result, sessionId, cwd, timestamp, isCompactSummary/summary). Do NOT print secrets; skip any content with keys. (c) Any local documentation for the Workflow tool / ultracode (grep plugins cache for 'ultracode' or 'Workflow(' ). Report how a skill can recommend/encourage ultracode and how a skill's instructions can tell Claude to author a Workflow script.` },
]

phase('Read')
const reports = await parallel(READERS.map(r => () => agent(r.prompt, { label: r.key, phase: 'Read' }).then(t => ({ key: r.key, text: t }))))
const ok = reports.filter(Boolean)
phase('Critic')
const critic = await agent(`${CTX}
Below are research reports from parallel readers. Act as a completeness critic: identify contradictions, gaps (things the three skills will need that no report answered), and verify the 5 most load-bearing claims yourself by reading the cited files. Then answer the gaps you can by reading code. Output: (1) verified/refuted claims, (2) gap answers with citations, (3) remaining open questions.

${ok.map(r => `===== ${r.key} =====\n${r.text}`).join('\n\n')}`, { label: 'critic', phase: 'Critic' })
return { reports: ok, critic }
