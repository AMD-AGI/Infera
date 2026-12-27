# Claude Code skills for infera / agent_sys

Skills that let plain Claude Code find, create, fill and run agent_sys tasks,
using agent_sys's own definitions — task, handoff, validator, closure — without
starting the agent_sys runtime, and share them through an optional private
Knowledge repository.

| skill | use it when | it asks you |
|---|---|---|
| `infera-agent-sys` | **entry point** — any LLM deployment / serving / perf / kernel / profiling / bench / PD / agentic request (or agent_sys named). Uses the public Wiki first and permitted private knowledge as supplementary evidence, routes, offers to capture the result | — (respects `astk mode explicit`) |
| `agent-sys-prior-work` | find Wiki Tasks and Handoffs, supplement with allowed private knowledge, read, judge and report | the private repo URL, once when setup is permitted |
| `agent-sys-kernel-forge` | prepare, supervise, resume and review a Hyperloom Forge campaign from an Infera workset or native AKLR schema; reference the external AKLR KB | missing model/budget/resources before a costly campaign |
| `agent-sys-task-from-history` | work done interactively should become a re-runnable task — preferably ONE large decoupled task | the scope; where to store it (3 suggestions); back it up? |
| `experiment-result-packup` | an experiment, bench or debug effort reached a milestone: pack it into a self-contained reproduction kit beside the work (`<name>.packup_<date>/`); the base of `agent-sys-handoff-packup` | big files and logs |
| `agent-sys-handoff-packup` | a result should become a handoff agent_sys accepts; calls skill 1 if no task exists | where to store it (3 suggestions); big files and logs; back it up? |
| `agent-sys-task-runner` | try, debug or learn a task/package in Claude Code; recommends ultracode and runs the graph as a Workflow | the run dir and `--var`s; back up the handoffs? |
| `agent-sys-o11y-writer` | record a fleet's goals, runs, results, plans, machines, campaigns and incidents through the o11y door; register child sessions | — |
| `kernel-artifacts` | register, inspect or hand over optimized GPU kernel artifacts in a Git-backed kernel registry; lives in [`kernel_registry/skills/`](../../kernel_registry/skills/kernel-artifacts/SKILL.md) | — |

## Knowledge sources and private Knowledge policy

Every engaged entry skill consults the [Inference E2E Speedup Wiki](../../inference_wiki/README.md)
as its primary source. Its Tasks, Workflows, Handoffs and Graph provide
structured, evidence-backed guidance. A configured private Knowledge
repository supplements the Wiki with additional and informal observations.

To disable the private repository for a project, set the following in its
existing Claude Code `.claude/settings.json` or `.claude/settings.local.json`.
For one main session, set the same environment variable when starting Claude.

```json
{
  "env": {
    "INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE": "disabled"
  }
}
```

A project or session disable takes precedence over an enabled setting.
The main session can also explicitly direct the agent to disable private
knowledge for that session. ASTK reports the effective policy through
`astk mode`, and guards private operations. The Wiki and local-only
search remain usable. See the [project and main-session policy](docs/knowledge_repo.md#project-and-main-session-policy)
for configuration, session policy propagation, exit codes and the
private repository lifecycle.
The Forge skill's [source map](agent-sys-kernel-forge/references/sources.md)
explains current AKLR source selection, its declared Hyperloom ref and external
kernel knowledge references. It retains workset and AKLR measurement contracts.

## Install

These skills ship as Claude Code plugins of the marketplace `agent-sys` (`agent_sys/.claude-plugin/marketplace.json`);
the installer is [`agent_sys/install.sh`](../../install.sh) (this directory's `install.sh` forwards to it):

```bash
sh agent_sys/install.sh                       # the plugins (skills, entry skills, kernel registry, o11y) + post-install steps
sh agent_sys/install.sh --hook                # + keyword hint hook (UserPromptSubmit), --no-hook turns it off
sh agent_sys/install.sh --mode explicit       # entry skills only when agent_sys is named
sh agent_sys/install.sh --remote git@github.com:<org>/<repo>.git   # configure the optional private repo when permitted
sh agent_sys/install.sh --check               # report, change nothing
sh agent_sys/install.sh --dashboard yes       # also install claude-dashboard without asking
sh agent_sys/install.sh --migrate             # from an older install (o11y's agent-sys-local plugins)
sh agent_sys/install.sh --uninstall           # uninstall the plugins (their data is kept)
```

| plugin | skills |
|---|---|
| `agent-sys-skills` | every skill in this directory but the two entry skills; also the hint hook (off unless `--hook`) |
| `agent-sys-entry` / `agent-sys-entry-explicit` | `infera-agent-sys`, `agent-sys-prior-work`; one of the two is enabled, per trigger mode |
| `agent-sys-kernel-registry` | `kernel-artifacts`, from [`kernel_registry/skills/`](../../kernel_registry/skills/kernel-artifacts/SKILL.md) |

A directory marketplace runs its plugins in place: the skills track this checkout, and running the
installer from another checkout re-points the marketplace there. Skill names carry the plugin's prefix
(`/agent-sys-entry:infera-agent-sys`); the bare name works when nothing else owns it. The trigger mode
(`astk mode auto|explicit`) decides which entry plugin is enabled: `agent-sys-entry-explicit` loads the
copies in `modes/explicit/`, whose description says "only when agent_sys is named"; `astk render`
regenerates them after an entry skill is edited (a test checks they are current). The hint hook follows
the same switch.

On a terminal the installer then offers [claude-dashboard](https://github.com/uppinote20/claude-dashboard),
a **third-party** status line plugin (context, rate limits, cost), installed from upstream. It asks
first (default yes), with a disclaimer: the plugin is not written, reviewed or supported here and
runs with your user's permissions. It never installs without a yes (`--dashboard yes` or an
answer); with no terminal it skips. Its `calibrate-pricing` command fits per-model token prices
from a gateway's per-request cost header and produces Claude Code's `modelPricing` managed
setting, so `/cost` and the status line show the contracted cost rather than list price —
recommended when your gateway bills at its own rates. That command comes from
[uppinote20/claude-dashboard#118](https://github.com/uppinote20/claude-dashboard/pull/118): while
the installed version lacks it, the installer adds the PR's two runtime files from the PR's
reviewed commit and never overwrites a file. It installs, and adds files, only when the
`claude-dashboard` marketplace is upstream's, and only counts a user-scope install. A plugin update replaces the install directory;
`--check` then reports the command missing and the installer adds it again. These post-install steps
(with the o11y permission rule and shortcuts) are `agent_sys/tools/install/post_install.py`, which also
runs on its own.

The installer never deletes a file. An older install (skills linked into `~/.claude/skills/`, a
`settings.json` hint hook, o11y's own marketplace) is reported with the command that removes it;
`--hook` moves the older hint hook into the plugin once the plugin's option is set, `--migrate`
installs the o11y plugins from `agent-sys` and only then uninstalls the older ones (their data kept;
if the new ones fail, the older ones stay). `--repo` installs for the git repository that holds this checkout instead of for
your user (Claude Code's local scope; in a git worktree Claude Code keeps it in the main checkout's
`.claude/settings.local.json`, shared by every worktree); it has nothing to do with the knowledge repo,
which is `--remote`. The project and main session control whether private
knowledge is used, independently of installation scope. Two things stay per user even with `--repo`: the trigger mode (the entry plugin is
switched in every scope that has one, other repositories' local installs included; never another
repository's tracked `.claude/settings.json`) and the `--hook` option, which Claude Code keeps per user.
Claude Code also keeps one `agent-sys` marketplace registration per user, whatever the scope: every
install loads from the checkout it points at. So `--repo` refuses to re-point it while other installs
use it; run `--repo` from the checkout it points at, or the installer without `--repo` to move
everything to this checkout.
Requirements: Claude Code's `claude` CLI, `git` and `python3`. When `python3` lacks agent_sys's own
dependencies (every requirement of `agent_sys/pyproject.toml` and its commands; a stock system python
without pip, say), the installer looks for a conda python (`~/miniconda3`, `~/anaconda3`, `~/miniforge3`,
`~/mambaforge`) and offers to use it if it has them, or to add them with its pip; failing that it builds
agent_sys's venv, `$AGENT_SYS_HOME/share/agent_sys/venv`, with an editable install of this checkout. The
python chosen is recorded in `$AGENT_SYS_HOME/share/agent_sys/python`; `astk` re-runs itself with it, and
the installer offers links for `kernel-registry`, `agent-sys` and `env-mgr` in `~/.local/bin`. Both venvs are built with `uv`; without
it the installer offers astral's installer (`curl -LsSf https://astral.sh/uv/install.sh | sh`, shell
profiles left alone). Each of these is asked first, or `--yes`.

## Layout

```
agent-sys-*/SKILL.md, infera-agent-sys/   the skills (+ references/)
docs/primer.md            agent_sys in one page (what the skills rely on, from the code)
docs/calibration.md       how validators are set: strict on what matters, silent on the rest
docs/knowledge_repo.md    the shared repo's layout and lifecycle
lib/astk.py               the toolkit's CLI: python3 lib/astk.py <command> -h
lib/skillkit/             history, pkg, scaffold, hstore, validate, runner, wf, audit, secretscan,
                          remote (private Knowledge repository), search, settings (trigger mode and knowledge policy)
lib/skillkit/templates/handoff_check.py   generic validator copied into generated packages
hooks/prompt_hint.py      the hint hook (plugin option hint_hook): domain keywords -> hint to use the entry skill
modes/explicit/           generated explicit-mode copies of the two entry skills (astk render)
```

`astk` resolves its own path before importing, so a skill always runs its
checkout's agent_sys code. Every check goes through agent_sys's own
functions (`spec_loader.YamlPackage`, `handoff.readme.check`,
`handoff.content.check_items`, `handoff.digest.tree_digest`) and `agent-sys
show`. The skills also enforce private Knowledge access policy and the
documented handoff safety checks: the 4 MB / logs question and secret scan.

## astk commands

| command | does |
|---|---|
| `history list / digest` | sessions of a project; a redacted, reviewable digest of chosen sessions |
| `scaffold PLAN DEST` | plan.yaml → package, then agent_sys `show` |
| `show`, `inspect` | agent_sys's static check; leaves in order with waits-for, kinds, validators |
| `template`, `check`, `seal`, `audit`, `digest` | build and prove a handoff; publish it into an agent_sys-shaped store |
| `run-init`, `seed`, `prepare`, `run-program`, `finish`, `status`, `closure`, `workflow`, `export` | execute a package leaf by leaf; the generated Workflow drives the same commands |
| `remote init / status / sync / list / search / backup / promote / release-pr / install-skill` | permitted private Knowledge operations; `search --local-only` searches this checkout without private access |
| `mode [auto\|explicit] [--ask-remote yes\|no] [--prompt ...] [--prior-work]` | reports knowledge policy and entry trigger mode; switching enables the mode's entry plugin (standard library only) |
| `render` | regenerate `modes/explicit/` after editing an entry skill |

Exit codes are listed by `astk -h`; 4 means astk itself failed and 5 means
private Knowledge access is disabled.

## What differs from an agent_sys run

AI leaves run as Claude Code agents reading the same prompt text; the workspace is
not a git clone; a failed validation is shown to the executor and retried (≤ 3).
Handoff layout, seal and gate tests, validator contract and verdict rows are the
same. Full list: `agent-sys-task-runner/references/workflow_patterns.md` § divergences.

Tests: `agent_sys/tests/tools/test_skillkit*.py` (run in the agent_sys CI job).
