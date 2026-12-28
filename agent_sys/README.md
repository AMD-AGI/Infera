# agent_sys

agent_sys brings the team's LLM serving and performance work into Claude Code. Its plugins give an
interactive session the public Inference Wiki and optional supplemental private knowledge, a
task/handoff discipline that turns a result into something the next person can reuse, KernelForge
campaigns, and a dashboard that keeps a long optimisation moving and shows where it stands. You keep
working in the Claude Code TUI you already use, usually in tmux.

Begin Agent System performance work with the [Inference E2E Speedup Wiki](inference_wiki/README.md).
Its experiment loop and decision graph connect the curated
[reusable Task packages and qualified evidence](inference_wiki/tasks/README.md).
See the Wiki's [source review](inference_wiki/workflows/reference/reviewed-evidence.md) for selection,
publication status and reproduction limits. The Wiki is the primary knowledge source. A configured
private Knowledge repository provides supplemental informal evidence when project and session
policy permits its use.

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
| `agent-sys-entry-explicit` | Checks the user's request, then loads `infera-agent-sys` for an explicit optimization: it consults the Wiki first, supplements it with permitted private knowledge (`agent-sys-prior-work`), then routes |
| `agent-sys-skills` | Supporting instructions for tasks, handoffs, KernelForge, experiment packup and o11y |
| `agent-sys-kernel-registry` | `kernel-artifacts`: a Git-backed registry of optimized kernels and their test history |
| `agent-sys-o11y-door`, `agent-sys-o11y`, `agent-sys-o11y-dash` | the run ledger, timed kick / packup prompts, the analysis jobs and the dashboard ([`o11y/`](o11y/README.md)) |

Needs Claude Code's `claude` CLI, `git` and `python3`; if `python3` lacks agent_sys's dependencies,
the installer offers a conda python under `~` (`miniconda3`, `anaconda3`, …) or else agent_sys's own
venv, and `uv` (which builds the venvs) if it is missing. Use `--repo` to install in this
repository's local scope. See [installation and migration](tools/skill/README.md#install)
for older installations, including the retired keyword hook and `agent-sys-local` marketplace.

## 2. Optional private Knowledge repository

When private knowledge is permitted, optionally configure it once per user. The private repository
is a plain git repo of tasks and handoffs
(`release/`, `<user>/staging/`, `<user>/draft/`; [`tools/skill/docs/knowledge_repo.md`](tools/skill/docs/knowledge_repo.md)):

```bash
sh agent_sys/install.sh --remote git@github.com:<org>/<knowledge repo>.git
```

If unconfigured, `agent-sys-prior-work` offers setup when it is permitted. A project or main
session can disable private knowledge and use the public Wiki independently. Add
`INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE` with value `disabled` to the `env` block in the project's
`.claude/settings.json` or `.claude/settings.local.json`, or launch Claude with the same environment
variable. See [knowledge sources and policy](tools/skill/README.md#knowledge-sources-and-private-knowledge-policy).

## 3. Work

Start Claude Code normally. Begin the message with a direct request in English or Chinese
to use agent_sys for performance optimization. Give the goal in the opening sentence.

> Use agent_sys to optimize GLM-5.2 PD-disaggregated throughput on 8× MI355X.

The command `/agent-sys-entry-explicit:infera-agent-sys optimize throughput` works too.
Requests like “optimize throughput”, questions about agent_sys and bare skill names
leave the plugins idle. Old keyword settings and `AGENT_SYS_O11Y=true` cannot start a workflow.
The opt-in covers follow-up work in this Claude session. After `/clear` or a restart,
make a new explicit request.

- `infera-agent-sys` engages, opens the Wiki and invokes `agent-sys-prior-work`. It reports applicable
  procedures and qualified evidence, such as the Wiki's [serving optimization Workflow](inference_wiki/workflows/serving-optimization/README.md)
  and [GLM-5.2 Handoffs](inference_wiki/handoffs/INDEX.md#glm-5-2), supplemented by private Knowledge
  when configured and permitted.
- Kernel work goes through `agent-sys-kernel-forge`; a KernelForge campaign runs as a child session that
  the main session registers through the o11y door.
- `/as_o11y` opens the dashboard: **all** (a brief of every tab and the o11y settings in effect),
  **general** (task, baseline, target, best, tokens and time spent), **detail** (what each session is
  doing, recent runs, next plan, machines), **KernelForge** (hot operators, campaigns, stages) and
  **log** (info / warning / error). `ctrl+q` then `0` / `g` / `d` / `k` / `l` switch tabs;
  `/as_update_dashboard` refreshes it now. The kick and packup prompts keep the session moving and its
  records current.
- At a milestone, `experiment-result-packup` packs a reproducible result beside the work;
  `agent-sys-handoff-packup` turns it into a handoff. With permission and private Knowledge enabled,
   `astk remote backup` / `promote` / `release-pr` publish it for the next person.
  `agent-sys-task-from-history` captures *how* the work was done as a task; `agent-sys-task-runner` runs such a task in Claude Code.

## 4. Configure

To disable agent_sys and o11y even for explicit requests, merge this into a project's
`.claude/settings.json` or your private `.claude/settings.local.json` and restart Claude Code.

```json
{
  "env": {
    "AGENT_SYS_DISABLED": "1"
  }
}
```

For one launch, use `AGENT_SYS_DISABLED=1 claude`. A veto in the launch environment,
project settings or local settings wins even when another scope sets the value to
`0`. Linked Git worktrees also respect the main checkout's local settings. A disabled
project's sessions are excluded from observation by other projects. Remove each veto
and restart Claude Code to allow explicit requests again. Use `AGENT_SYS_O11Y=off`
if you want to allow agent_sys while keeping observability off.

- Test a request without starting a workflow with `python3 agent_sys/tools/skill/lib/astk.py mode --prompt "Use agent_sys to optimize throughput"`.
  This command reads the environment of the calling shell. Claude Code supplies project settings to its plugins.
- `python3 agent_sys/tools/skill/lib/astk.py mode` also reports the effective private Knowledge policy.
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
