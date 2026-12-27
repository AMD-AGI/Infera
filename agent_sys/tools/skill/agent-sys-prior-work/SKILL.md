---
name: agent-sys-prior-work
description: Use when invoked by the infera-agent-sys entry skill, or when the user asks about prior work for an LLM deployment / serving / performance / kernel / profiling / bench task - "有没有人做过 / 之前的结果 / 知识库里有没有 / prior work / is there a task or handoff for this". Searches the public Inference Wiki first, then permitted private Knowledge repository material as supplementary evidence, and reports relevant Tasks and Handoffs before work continues. Usually invoked by the infera-agent-sys entry skill. Also handles one-time private repository setup when permitted.
metadata:
  explicit_description: Use ONLY when invoked by the infera-agent-sys entry skill or when the user explicitly names agent_sys (agent_sys, agent-sys, agentsys, its knowledge repo, an agent_sys task or handoff) and asks about prior work. The user set explicit mode - do not use it for generic LLM or performance requests. Searches the public Inference Wiki first, then permitted private Knowledge repository material, and reports relevant Tasks and Handoffs.
---

# Prior work — what the team already knows about this

A **task** says how a kind of work is done (a tested procedure: STEPS with
acceptance checks, traps, the bar its validators enforce); a **handoff** is
what someone achieved (numbers, environment, scripts, gotchas). Either can save
hours; either can mislead if its context differs. This skill finds them and
says which.

```bash
SKILL_ROOT="$(realpath "${CLAUDE_SKILL_DIR}/..")"
ASTK="$SKILL_ROOT/lib/astk.py"     # executable; one word, so `$ASTK cmd` works in bash and zsh
WIKI="$SKILL_ROOT/../../inference_wiki"
```

## 0. Gate (skip when the entry skill invoked you — it already checked)

```bash
$ASTK mode --prior-work --prompt-file - <<'PROMPT'   # exit 0 = go on, 1 = step aside silently
<the user's request, verbatim>
PROMPT
```

Any other exit code means astk is broken, not "step aside": tell the user in
one line (quote the error), then continue as far as it works.

## 1. Read the Wiki and respect the knowledge policy

Open `$WIKI/README.md` on every engaged request. Use its entry paths, Task
catalog, Handoff index, Workflow catalog, tags and Graph to find the
relevant procedures and published evidence. Reuse the entry skill's Wiki
findings if it already collected them.

Check the effective policy from `$ASTK mode` and the main session's
instructions. A project or main-session opt-out disables private knowledge
for this work, including configuration, sync, status, retrieval, direct reads
from an existing clone, imported private skills and backup. Pass the policy
to every teammate or Workflow child. For a natural-language opt-out, prefix
every ASTK command with `INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE=disabled` and
continue only with the Wiki and local items. While disabled, `$ASTK mode`
reports installed links into the configured or default private clone; skip
these skills. See
`$SKILL_ROOT/docs/knowledge_repo.md` for project and session settings.

## 2. Search the Wiki and then allowed supplemental sources

Search terms include the engine (sglang, vllm, atom), model, hardware,
operator or kernel, metric (throughput, TTFT), method (profiling, PD
disaggregation, Hyperloom, AKLR) and user's own words. Use Wiki tags and
stable IDs for exact lookup; combine them with the Graph's diagnostic,
cause and candidate-solution queries. The Wiki README documents these
commands.

```bash
python3 "$WIKI/utils/find.py" agent_sys_type:handoff model:glm-5-2
$ASTK remote search <terms...> --local-only --limit 10
```

The local-only lexical search reads canonical Wiki Task and Workflow pages,
bundled example packages, and Handoffs with local evidence. It complements
the Wiki's tag and Graph queries. It never contacts or reads the private repository.
In a disabled session there is no private setup or supplemental search.

If private knowledge is enabled, check whether it is configured with
`$ASTK remote status --offline`. Exit 5 means private use is disabled;
stop all private-repository actions. Exit 3 means no repository is
configured. If `$ASTK mode` shows `ask_remote: yes`, offer setup once
(AskUserQuestion): configure now / not now / never ask again. Ask for the
repo URL and confirm the user name (default: the local part of
`git config user.email`). Otherwise continue with the Wiki.

```bash
$ASTK remote init --url <git url> [--user <name>] [--clone <dir>]
$ASTK mode --ask-remote no       # "never ask again", if chosen
```

When private knowledge is enabled and configured, search it as a
supplement even when the Wiki already has applicable guidance. Keep its
informal or newer evidence distinct from the Wiki's public collection.

```bash
$ASTK remote search <terms...> --no-local --limit 10
$ASTK remote search <other terms...> --no-local --no-sync --type handoff
```

The first command attempts a sync; the second searches the existing private
clone only. A `weak` hit matched few terms. A `local` hit represents bundled
work from this checkout. The lexical ranking helps identify candidates to
read; source priority and applicability come from the Wiki and the measured
conditions. For Forge hits, use the current Hyperloom migration entry and
external AKLR KB references, preserving historical source revisions and
measurements.

## 3. Read and judge the candidates

Read the most relevant Wiki results, then the allowed supplemental private
hits (usually 3–8, in parallel if there are many). Keep source tier and
evidence boundaries visible. A public Wiki Handoff's `README.md` links its
primary evidence; a Task or Workflow defines the procedure and acceptance
contract. Follow the Wiki's package export instructions before running a
native template.

For permitted private material, never execute directly from the clone. If
you see a secret, tell the user and do not copy it.

- **task**: read `assets/main.task/readme.md`, leaf and validator readmes,
  and `plan.task.yaml.txt`.
- **handoff**: read `content/README.md`, result files, `items/env/`,
  `validation.yaml` and `META.astk.json` where present.

Judge the model, engine and version, hardware, workload, scope, measured
target, acceptance contract and known limitations. For private records
consider the tier (release > staging > draft), revision age, validation,
and possible value as a new lead. Preserve the Wiki's evidence-backed
guidance as the primary basis for decisions.

## 4. Report, then continue

Tell the user, briefly (their language), marking Wiki entries and permitted
private results separately:

| item | tier · who · when | what it is | why relevant | how to use it | caveats |
|---|---|---|---|---|---|

then one line of recommendation (e.g. "run task X with the runner, seeded
from handoff Y; skip Z, it is for a different GPU"). Nothing relevant is a
useful one-line answer. If the entry skill invoked you, return the report and
stop — it routes the work; otherwise continue the user's work, citing the item
path whenever you rely on it.

## Observability

In an agent_sys o11y fleet, record goals, run starts and ends, results, plans, campaigns and incidents
with the `agent-sys-o11y-writer` skill (tools `ledger_append`, `session_register`);
never edit the run ledger by hand.
