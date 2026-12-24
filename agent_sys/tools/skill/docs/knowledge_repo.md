# The private Knowledge repository

The [public Inference Wiki](../../../inference_wiki/README.md) is the primary
knowledge source for Agent System. It contains curated Tasks, Workflows,
qualified Handoffs and the Graph of diagnostic and optimization relationships.

An optional private git repo shared by the team holds supplemental agent_sys **tasks** (how to do a
kind of work) and **handoffs** (what someone achieved). Configured once per
user with `astk remote init --url <git url>` when use is permitted; the clone defaults to
`~/.cache/infera-agent-sys/knowledge`, the config to
`~/.config/infera-agent-sys/config.json`. Every checkout of the user reads
that file, and older ASTK versions accept only its `url`, `clone`, `user`
and `branch` keys, so `remote init` writes nothing else there; it records
the clone locations it has configured beside it, in `config.clones.json`.
A `previous_clones` key that a pre-release ASTK wrote into `config.json` is
moved there the next time a current ASTK reads the config.

```
release/{tasks,handoffs}/<name>/          reviewed; changed ONLY by a merged pull request
<user>/draft/{tasks,handoffs}/<name>/     where backups land (astk remote backup)
<user>/staging/{tasks,handoffs}/<name>/   promoted from draft after the user's own review
```

A task item is the package as written (`main.yaml`, `steps/`, `assets/`,
`plan.task.yaml.txt`), symlinks dereferenced; a handoff item is `content/`
(`README.md` + `items/`), plus `manifest.yaml` and `validation.yaml` when it
was sealed. Each carries `META.astk.json`: type, name, user, tier, summary,
tags, context, source path and host, time, the agent_sys commit, and for a
handoff its digest. A tier name cannot be a user name (user `release` would
write straight into `release/`).

## Project and main-session policy

Use Claude Code's standard project settings environment block. Add this key
to the existing `.claude/settings.json` to disable access for that project,
or to `.claude/settings.local.json` for a local project setting.

```json
{
  "env": {
    "INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE": "disabled"
  }
}
```

For a single main session, launch Claude Code with an inherited environment
or a session settings override:

```bash
INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE=disabled claude
claude --settings '{"env":{"INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE":"disabled"}}'
```

The default is `enabled`. An explicit `disabled` value in the inherited
environment or either project settings file is restrictive and cannot be
overridden by `enabled` in another scope. ASTK checks the project specified
by `CLAUDE_PROJECT_DIR` when set, or locates the project settings from the
working directory. A repository root opt-out also applies in nested
projects. Linked worktrees share the main checkout's local settings, which
ASTK locates with Git. If Git is unavailable or cannot reach the main
repository, for example in a container that mounts only the worktree,
private access is disabled and the diagnostic names the worktree and the
Git failure. Use an inherited environment setting to preserve the
same policy when executing in another checkout or workspace. Invalid
values or unreadable/malformed settings disable private access and report
a diagnostic. Configuration scopes and environment settings follow the
[Claude Code settings reference](https://code.claude.com/docs/en/settings).

A user can also explicitly disable private knowledge in the main-session
conversation. The agent must honor that instruction immediately, record
it in the mission if present, propagate it to child agents and prefix
every subsequent ASTK command with
`INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE=disabled`. This matters because each
Bash call has a fresh shell. The agent must skip private setup, status,
sync, search, direct reads of an existing clone, installed private skills
and remote backup. Local work and public Wiki access continue.

`astk mode` reports the effective `private_knowledge: enabled|disabled`
policy. When disabled, commands that use the private repository return
exit 5 before its configuration or clone is accessed. The search
command falls back to local-only lookup; `remote search --local-only`
explicitly selects that behavior in either mode. Combining
`--local-only` and `--no-local` is a usage error; `--no-local` is refused
when private access is disabled. Neither an installed clone nor
`ask_remote: yes` re-enables access.

The `disabled`, `disable` and `off` aliases for `astk mode` and
`agent_sys/install.sh --mode` select explicit entry trigger mode.
Set `INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE=disabled` as above to disable
private Knowledge access.

When private Knowledge is disabled, `astk mode` and `agent_sys/install.sh
--check` report direct skill links into the default clone, the configured
clone and earlier clones recorded by `remote init` beside that configuration.
The check uses local configuration and link metadata. It covers the user
skills directory and `.claude/skills` from the working directory and session
project up to their Git roots. Review custom install directories and links
from other configurations separately. These installations may remain visible
to Claude Code. Skip the reported skills in the disabled session. To remove an old installation,
the user can inspect the reported link with `readlink` and unlink that
specific skill entry from the Claude configuration before restarting Claude.

This policy concerns the user's private Agent System Knowledge repository.
Public Wiki lookup and authorized external technical resources such as the
AKLR Kernel Optimization Book remain available. ASTK enforces the policy
at its private repository entry points; agents must also observe the
policy when using ordinary filesystem, Git, web tools or local ASTK package
commands given an explicit path.

## Lifecycle

| step | command | who decides |
|---|---|---|
| back up | `astk remote backup <path> --summary "..." --tag ...` → `<user>/draft/` | the user, when a skill asks after producing a task or handoff |
| promote | `astk remote promote task\|handoff <name>` → `<user>/staging/` | the user, after reading it again |
| release | `astk remote release-pr task\|handoff <name>` → branch `release/<user>-<type>-<name>` + pull request | reviewers, by merging the PR |

Every write is one commit built on the remote's current tip with git plumbing
and pushed by hash; the local clone only fast-forwards. A failure (push race,
hook, bad input) changes nothing, two hosts backing up the same name get
`name` and `name.v2`, and nothing is ever deleted or overwritten.
`astk remote backup --dry-run` shows what would be published.

## What a backup refuses

Every file to be published is read once, streaming, audited, and exactly those
bytes are written (for a task, the targets of its symlinks; for a sealed
handoff, its records too). A handoff that changes while it is read is refused.

- A literal secret or unfilled template text: refused (exit 1). Every file is
  scanned whatever its size; gzip / bzip2 / xz are decompressed first (up to 1 GB),
  UTF-16 is decoded, and in a binary (a NUL in its first 8000 bytes) only the
  printable strings are read.
- A file over 4 MB: needs the user's yes, `--allow-big` (it is still scanned).
- What the scan cannot vouch for — zip / zstd / 7z, a corrupt stream, a
  decompression bomb, or a secret-looking string inside a binary (a string
  table as often as a secret): needs the user's yes after checking it by hand,
  `--allow-unscanned`.

## Finding things

The Wiki's [retrieval guide](../../../inference_wiki/README.md#find-candidate-solutions)
and [Task catalog](../../../inference_wiki/tasks/README.md) are the primary
entry points. Use `astk remote search <terms> --local-only` for lexical
search of canonical Wiki Tasks and Workflows, bundled example packages and
public Handoffs with local evidence. The Wiki's tags and Graph provide
structured retrieval across canonical entries.

When private access is enabled and configured, use
`astk remote search <terms> --no-local` to sync and discover supplementary
private knowledge. The default search combines local and permitted private
items. Search ranks matches by term overlap (Chinese domain words are
expanded to English); private tiers contribute release > staging > draft
weights. `agent-sys-prior-work` reads candidates and evaluates their
applicability and evidence. Search and list never follow a symlink out of an
item, and malformed `META.astk.json` fields are normalized.

A permitted private task may ship a Claude Code skill.
`astk remote install-skill <name>` syncs, finds the skill by its frontmatter
name (release, then staging, then draft; your own first) and links it into
the user skills directory (`$CLAUDE_CONFIG_DIR/skills/`, by default
`~/.claude/skills/`) or into the directory given with `--dest`, such as a
project's `.claude/skills/`. The link points into the clone so a sync keeps
it current. An existing entry that is not such a link is left alone. For PD
serving optimization use the public Wiki's [serving workflow](../../../inference_wiki/workflows/serving-optimization/README.md).
