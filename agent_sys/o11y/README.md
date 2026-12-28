# `o11y` — observe and nudge a fleet of interactive Claude Code sessions

One **main** Claude Code session, driven by the user from tmux, coordinates **child** sessions it starts
(a KernelForge campaign is the usual one). This package keeps the main session pushing, records what the
fleet did at the level a person needs, and shows where the optimisation stands — without any service the
user has to run.

| | |
|---|---|
| Specification | [`docs/spec.md`](docs/spec.md) — the properties and the acceptance criteria |
| Design | [`docs/design.md`](docs/design.md) — layout, protocol, trigger, analysis, display, test plan |
| Protocol | [`protocol/schemas/`](protocol/schemas/) — one JSON Schema per exchanged file |
| Tests | [`tests/`](tests/) — `tests/mods/` (the two mods), the Python suites beside it |

## What it does

| Part | Runs as | Does |
|---|---|---|
| **Ledger door** | plugin `agent-sys-o11y-door`, every fleet session: MCP server `o11y`, CLI, backstop hook | the run ledger and the other agent-facing operations, every record schema-checked; reports a ledger write that bypassed the door |
| **Trigger** | mod in plugin `agent-sys-o11y`, main session only | timed kick and packup prompts, the fleet registry, one question per unregistered session, analysis requests by counting tool calls and turns |
| **Analysis** | jobs in plugin `agent-sys-o11y` (`server/o11y-run --kind extract\|log\|facts`), one-shot processes the trigger starts | ledger records extracted from histories, levelled records (info / warning / error), and the facts the display shows, reading each history incrementally |
| **Display** | mod in plugin `agent-sys-o11y-dash`, main session only | a pane (all / general / detail / KernelForge / log; narrow or wide), a one-line band, configuration forms |

The parts never import one another; they exchange only the files of [`protocol/`](protocol/), under the
fleet root `$AGENT_SYS_HOME/state/o11y/fleets/<slug(launch dir)>/`, pinned per session at activation
(design §4, §5).

## Who uses it

Start with a direct user request such as `Use agent_sys to optimize throughput`. The
[entry plugin](../README.md#3-work) grants access to that Claude session and process.
Skill calls, commands that open a dashboard, old pins and `AGENT_SYS_O11Y=true` cannot
start a fleet. After `/clear` or a new process, ask explicitly again. Reauthorizing
after `/clear` in the same process restores the link to runs started before the clear.
An adopted child can use the tools only while its registered parent is active and
authorized. A new main must register the child again.
Agents in the fleet use the door's tools (`ledger_append`, `ledger_query`,
`session_register`, `fleet_status`) through the
`agent-sys-o11y-writer` skill (`agent_sys/tools/skill/agent-sys-o11y-writer/`). Nothing in `agent_sys`
imports this package.

## Install

`sh agent_sys/install.sh` (see [`agent_sys/README.md`](../README.md)) installs the three plugins with the rest
of agent_sys from the directory marketplace `agent-sys` (`agent_sys/.claude-plugin/marketplace.json`), builds
the Python runtime (the env_mgr recipe `env_mgr/recipes/o11y.yaml`: a venv in the prefix), and then, asking
first and backing each file up:

1. adds `mcp__plugin_agent-sys-o11y-door_o11y__*` to `permissions.allow` in your user settings, so the door's
   tools run without a prompt each time;
2. merges the `bindings` block of `plugins/agent-sys-o11y-dash/keybindings.snippet.json` (prefix `ctrl+q`)
   into your `keybindings.json`, leaving any key you already bound alone.

The same by hand:

```bash
cd agent_sys && uv run env-mgr install env_mgr/recipes/o11y.yaml --path "$AGENT_SYS_HOME" && cd ..
claude plugin marketplace add agent_sys
for p in agent-sys-entry-explicit agent-sys-skills agent-sys-o11y-door agent-sys-o11y agent-sys-o11y-dash; do claude plugin install "$p@agent-sys"; done
```

Plugins installed from o11y's former marketplace `agent-sys-local` would run twice beside these; the
installer leaves the o11y plugins out until `sh agent_sys/install.sh --migrate`, which installs these
first and uninstalls the older ones only once all three are enabled.

Development: `claude --plugin-dir agent_sys/o11y/plugins/agent-sys-o11y-door --plugin-dir
agent_sys/o11y/plugins/agent-sys-o11y --plugin-dir agent_sys/o11y/plugins/agent-sys-o11y-dash` (overrides an
installed copy; the mods reload on save, once the current turn has ended).

## Use

| Environment variable | Meaning |
|---|---|
| `AGENT_SYS_DISABLED` | `1` vetoes agent_sys and o11y, even for explicit requests. [Per-project settings](../README.md#4-configure) |
| `AGENT_SYS_O11Y` | Unset or `true` allows an explicitly authorized main. `child` permits a registered child of an active main. Other values turn off o11y |
| `AGENT_SYS_O11Y_FLEET_DIR` | the fleet root, overriding the default under the prefix |
| `AGENT_SYS_O11Y_PARENT_SESSION_ID` | set for a child by `session_register` |
| `AGENT_SYS_O11Y_OTEL_DIR` | the optional collector's working directory on local disk |
| `AGENT_SYS_HOME` | env_mgr's prefix (default `~/.infera_agent_sys`); must be absolute and canonical |

Children are launched with the command `session_register` returns, which carries the child variables.
Until authorization, the MCP server answers with an empty tool list, the dashboard stays
hidden and no analysis or scheduled prompts run. For an optional telemetry copy,
`o11y-launch --otel` requires an already authorized main. It checks the new process's
working directory for the project veto, including the main checkout's
`.claude/settings.local.json` for linked Git worktrees. The old
`AGENT_SYS_O11Y_OTEL` environment variable cannot start a collector.

Keys (after merging the snippet): `ctrl+q`, then `q` menu · `0` all (the default tab: a brief of every tab
and the configuration in effect) · `g` general · `d` detail · `k` KernelForge · `l` log · `m` narrow/wide ·
`b` band · `t` / `a` / `v` trigger / analysis / display configuration. The same actions are slash commands:
`/as_o11y`, `/as_o11y-all`, `/as_o11y-general`, `/as_o11y-detail`, `/as_o11y-kf`, `/as_o11y-log`,
`/as_o11y-mode`, `/as_o11y-band`, `/as_o11y-cfg-trigger`, `/as_o11y-cfg-analysis`, `/as_o11y-cfg-display`.
`/as_update_dashboard` refreshes the dashboard now: the main session is asked to update its run ledger
(and relays that to its children), and the extract, log and facts jobs run at once and again when that turn ends.
(Before 2026-11-25 they were `/o11y…`; a keybindings file merged earlier must be merged again.)

Configuration lives in `<fleet root>/config/{trigger,analysis,display}.json` (omitted keys take the
schema defaults); the configuration forms write it.

## Build

The two mods are TypeScript bundled by esbuild into each plugin's single hooks module. **The bundles
(`plugins/*/mods/dist/*.js`) are committed**: a directory-marketplace install runs the source tree, so a
user needs no node. After changing `plugins/*/mods/src/` or `protocol/ts/`:

```bash
cd agent_sys/o11y && npm ci && npm run build && npm run check && npm test
```

`npm test` fails when a committed bundle differs from a fresh build. Running sessions hot-reload
`plugins/*/mods/dist` on save, so `npm run build` builds in a copy (`.build/`), runs `claude plugin validate`
(`CLAUDE_BIN`, else `claude` on `PATH`) and the mods tests there, and only then replaces the bundles.

## What is inside

| Path | What |
|---|---|
| `protocol/schemas/` | the protocol: JSON Schema 2020-12, one file per exchanged document or record; `common.v1` holds shared definitions |
| `protocol/test_vectors/` | vectors shared by the Python and TypeScript tests |
| `protocol/py/` | `o11y_protocol`: schemas, append and atomic write, fleet root, slug |
| `protocol/bundles/` | generated self-contained schemas |
| `protocol/ts/` | the mods' protocol layer: validator for a declared keyword subset, defaults, config reader, write rule, fleet root, slug, sanitize |
| `plugins/agent-sys-o11y-door/` | MCP server, CLI and backstop hook |
| `plugins/agent-sys-o11y/` | trigger mod (`mods/src/trigger/`: registry, schedule, counters, spawn, otel_health, index), analysis jobs (`server/`), collector launcher (`bin/o11y-launch`); `door` symlinks the door's `server/` |
| `plugins/agent-sys-o11y-dash/` | display mod (`mods/src/display/`: frame, one renderer per tab, forms, index), keybindings snippet |
| `plugins/*/protocol` | symlink to `../../protocol` |
| `package.json`, `build.mjs` | the esbuild build of both mods |
| `../env_mgr/recipes/o11y.yaml` | the venv recipe |
| `tests/mods/` | protocol-layer and mod unit tests, drift tests (prefix, slug, schema keywords and defaults), bundle freshness; acceptance criteria by number (`*.criteria.test.ts`; `live.test.ts` with `O11Y_LIVE_DIR`, `CLAUDE_BIN` and credentials) |
| `tests/protocol`, `tests/door`, `tests/analysis` | pytest; live tests with `O11Y_LIVE=1` |
| `docs/` | specification and design |

Live tests put their runs in `O11Y_LIVE_DIR`: local disk, outside any repository (Claude Code reads a
project's settings, hooks and CLAUDE.md) and not directly under `$HOME`: `/var/tmp/<user>.o11y_live`, mode 0700.
