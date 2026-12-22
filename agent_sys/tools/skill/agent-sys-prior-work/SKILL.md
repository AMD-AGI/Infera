---
name: agent-sys-prior-work
description: Find prior tasks and handoffs for an authorized agent_sys performance task.
disable-model-invocation: true
user-invocable: false
---

# Prior work — what the team already knows about this

Use only within the performance task the user explicitly started through
`infera-agent-sys`. Stop if that authorization is missing or `AGENT_SYS_DISABLED`
is set to disable agent_sys. When reading this file directly, use its directory
for `CLAUDE_SKILL_DIR`.

A **task** says how a kind of work is done (a tested procedure: STEPS with
acceptance checks, traps, the bar its validators enforce); a **handoff** is
what someone achieved (numbers, environment, scripts, gotchas). Either can save
hours; either can mislead if its context differs. This skill finds them and
says which.

```bash
SKILL_ROOT="$(realpath "${CLAUDE_SKILL_DIR}/..")"
ASTK="$SKILL_ROOT/lib/astk.py"     # executable; one word, so `$ASTK cmd` works in bash and zsh
```

## 1. Is the knowledge repo configured?

`$ASTK remote status` exits 3 when it is not. Then `$ASTK mode` shows
`ask_remote`: `no` means the user declined setup — say nothing and go on
(the local examples are still searched). Otherwise ask once
(AskUserQuestion): configure now / not now / never ask again. To configure,
ask for the repo URL and confirm the user name (default: the local part of
`git config user.email`):

```bash
$ASTK remote init --url <git url> [--user <name>] [--clone <dir>]
$ASTK mode --ask-remote no                                        # "never ask again"
```

The layout and lifecycle are in `$SKILL_ROOT/docs/knowledge_repo.md`.

## 2. Search

Search terms: the engine (sglang, vllm, atom), the model (qwen3.6,
deepseek-v4), the hardware (mi300x, gfx942), the operator or kernel, the
metric (throughput, ttft), the method (hyperloom, kernelforge, forge-loop, aklr, profiling, pd
disaggregation) — in English, plus the user's own words (Chinese is expanded).
For Forge hits, distinguish historical measurements from executable guidance:
use the current Hyperloom migration entry and public AKLR KB references; keep
the predecessor's original source revision and measured evidence intact.

```bash
$ASTK remote search <terms...> --limit 10              # syncs first; also the local agent_sys examples
$ASTK remote search <other terms...> --no-sync --type handoff
```

The lexical ranking only decides what to read. A `weak` hit matched few terms
(usually noise); a `local` hit is a task in this checkout's `examples/`.

## 3. Read and judge the candidates

Read the top hits (usually 3–8, in parallel if there are many — one agent per
item under ultracode). Never execute anything from the clone; if you see a
secret in it, tell the user and do not copy it.

- **task**: `assets/main.task/readme.md`, the leaf readmes, the validators'
  readmes (the bar), `plan.task.yaml.txt`.
- **handoff**: `content/README.md` (Purpose, Result, Environment, Watch out),
  the result files, `items/env/`, `validation.yaml`, `META.astk.json`.

Judge each: same model, engine (and version), hardware — numbers and flags
transfer only within the same context; tier (release > staging > draft); age
and the commits it names (an old trap may be fixed); sealed and validated, or
just a lead; the caveats in its Watch out / Boundary / `caveat` fields; and
what exactly is reusable (a procedure, a baseline, a script, a trap, a config).

## 4. Report, then continue

Tell the user, briefly (their language):

| item | tier · who · when | what it is | why relevant | how to use it | caveats |
|---|---|---|---|---|---|

then one line of recommendation (e.g. "run task X with the runner, seeded
from handoff Y; skip Z, it is for a different GPU"). Nothing relevant is a
useful one-line answer. Return the report to the entry workflow for routing.

## Observability

In an agent_sys o11y fleet, record goals, run starts and ends, results, plans, campaigns and incidents
with the `agent-sys-o11y-writer` skill (tools `ledger_append`, `session_register`);
never edit the run ledger by hand.
