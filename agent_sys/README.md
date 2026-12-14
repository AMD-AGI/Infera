# agent_sys

agent_sys brings the team's LLM serving and performance work into Claude Code. Its plugins give an
interactive session the team's knowledge base (tasks and handoffs earlier work left behind), a
task/handoff discipline that turns a result into something the next person can reuse, KernelForge
campaigns, and a dashboard that keeps a long optimisation moving and shows where it stands. You keep
working in the Claude Code TUI you already use, usually in tmux.

Start public PD serving optimization with the [Inference E2E Speedup Wiki](inference_wiki/README.md).
Its experiment loop and decision graph link to the original
[Infera Knowledge task packages and validated evidence](inference_wiki/tasks/README.md).
See the Wiki's [source review](inference_wiki/workflows/reference/reviewed-evidence.md) for selection,
publication status and reproduction limits. A remote knowledge base is optional.

## 1. Install

```bash
sh agent_sys/install.sh            # once per checkout; re-run after pulling, or from another checkout to switch
sh agent_sys/install.sh --check    # what is installed; changes nothing
```

It registers this checkout's `agent_sys/` as the Claude Code marketplace `agent-sys`, installs its plugins
(they run in place, so they track the checkout), builds the o11y runtime (a venv under
`$AGENT_SYS_HOME`, default `~/.infera_agent_sys`), and asks before each remaining step: agent_sys's
Python dependencies if missing, the permission rule for the o11y door's tools, the o11y shortcuts, and the third-party status line
[claude-dashboard](https://github.com/uppinote20/claude-dashboard). It never deletes a file.

| Plugin | What it adds |
|---|---|
| `agent-sys-entry` | `infera-agent-sys`, the entry skill: on an LLM serving / perf / kernel request it first looks for prior work (`agent-sys-prior-work`), then routes |
| `agent-sys-skills` | `agent-sys-task-from-history`, `agent-sys-handoff-packup`, `experiment-result-packup`, `agent-sys-task-runner`, `agent-sys-kernel-forge`, `agent-sys-o11y-writer`; the optional keyword hint hook |
| `agent-sys-kernel-registry` | `kernel-artifacts`: a Git-backed registry of optimized kernels and their test history |
| `agent-sys-o11y-door`, `agent-sys-o11y`, `agent-sys-o11y-dash` | the run ledger, timed kick / packup prompts, the analysis jobs and the dashboard ([`o11y/`](o11y/README.md)) |

Needs Claude Code's `claude` CLI, `git` and `python3`; if `python3` lacks agent_sys's dependencies,
the installer offers a conda python under `~` (`miniconda3`, `anaconda3`, …) or else agent_sys's own
venv, and `uv` (which builds the venvs) if it is missing. Useful options: `--hook`
(keyword hint), `--mode explicit` (the entry skills engage only when you name agent_sys), `--yes` (the
asked steps without asking), `--repo` (install for the git repository holding this checkout instead of
for your user), `--uninstall`; `sh agent_sys/install.sh -h` lists them all. Details:
[`tools/skill/README.md`](tools/skill/README.md#install).

## 2. Connect the knowledge base

Once per user. The knowledge base is a plain git repo of tasks and handoffs
(`release/`, `<user>/staging/`, `<user>/draft/`; [`tools/skill/docs/knowledge_repo.md`](tools/skill/docs/knowledge_repo.md)):

```bash
sh agent_sys/install.sh --remote git@github.com:<org>/<knowledge repo>.git
python3 agent_sys/tools/skill/lib/astk.py remote install-skill pd-agentx-tuning   # a skill shipped in it
```

Skipped, `agent-sys-prior-work` offers the same setup the first time it needs the repo.

## 3. Work

Start the main session with the dashboard on, and describe the goal:

```bash
AGENT_SYS_O11Y=true claude
```

> Optimise GLM-5.2 PD-disaggregated agentic throughput on 8× MI355X (tok/s/chip). Baseline is …, target …

- `infera-agent-sys` engages and first runs `agent-sys-prior-work`: it reports what the knowledge base
  already holds — e.g. the release handoff `glm52-dpa-kernel-e2e` and the `pd-agentx-tuning` skill
  distilled from GLM-5.2 — before any machine is touched.
- Kernel work goes through `agent-sys-kernel-forge`; a KernelForge campaign runs as a child session that
  the main session registers through the o11y door.
- `/as_o11y` opens the dashboard: **all** (a brief of every tab and the o11y settings in effect),
  **general** (task, baseline, target, best, tokens and time spent), **detail** (what each session is
  doing, recent runs, next plan, machines), **KernelForge** (hot operators, campaigns, stages) and
  **log** (info / warning / error). `ctrl+q` then `0` / `g` / `d` / `k` / `l` switch tabs;
  `/as_update_dashboard` refreshes it now. The kick and packup prompts keep the session moving and its
  records current.
- At a milestone, `experiment-result-packup` packs a reproducible result beside the work;
  `agent-sys-handoff-packup` turns it into a handoff, and `astk remote backup` / `promote` / `release-pr`
  publish it for the next person. `agent-sys-task-from-history` captures *how* the work was done as a
  task; `agent-sys-task-runner` runs such a task in Claude Code.

## 4. Configure

- `python3 agent_sys/tools/skill/lib/astk.py mode auto|explicit` — when the entry skills engage
  (explicit: only when agent_sys is named); it switches the entry plugin, from the next session.
- In the session, `/as_o11y-cfg-trigger`, `/as_o11y-cfg-analysis` and `/as_o11y-cfg-display` edit the
  kick / packup cadence, the analysis models and the display.
- Development: the plugins run from this checkout, so an edited skill loads in the next session (or after
  `/reload-plugins`); the o11y mods are rebuilt as [`o11y/README.md`](o11y/README.md#build) describes.

## Legacy mode: the agent_sys CLI

agent_sys also runs a workflow on its own: `agent-sys run` loads a task package, schedules its tasks,
gives each an isolated environment and refuses to let an unchecked handoff reach the next task. The
runtime, the package format and its specifications are in [`README.legacy_mode.md`](README.legacy_mode.md);
the skills use the same task, handoff and validator definitions.

```bash
pytest agent_sys                   # every package, the skills' toolkit and the installer
```
