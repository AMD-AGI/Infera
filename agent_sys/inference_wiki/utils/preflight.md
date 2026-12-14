# Check the serving optimization tools

**Tags** `scope:di` `goal:max-tput` `kind:tool` `stage:all` `method:preflight` `method:serena` `method:lsp` `method:observability`

Run the CPU smoke from the Infera checkout after workspace setup. The check inspects and type-checks the bundled hello-world package without dispatching any leaves. With the default options it also probes the Docker daemon, Claude authentication, plugins in launch scope, Serena MCP, the o11y MCP door and the active GitHub CLI account. The external command probes use a time limit and the script prints only verdicts. It exits nonzero when a requested check fails.

```bash
python3 agent_sys/inference_wiki/utils/preflight.py --package-only
python3 agent_sys/inference_wiki/utils/preflight.py --project "$PWD"
```

Use `--project` to select the directory that launches Claude Code and `--serena-mcp` if the server has a different name, such as `plugin:serena:serena`. Use `--skip-github` if the optimization only uses local or anonymous sources. Run probes where they are used. The static package smoke can run in a CPU container with Python and the Agent System dependencies. Run the full preflight in the control environment with the registered Claude plugins and access to the chosen Docker daemon.

## Install and diagnose

| Failed check | What to inspect |
| --- | --- |
| ASTK package | Use the [Agent System installer](../../README.md#1-install), then run `sh agent_sys/install.sh --check` and read the detailed report. The installer's exit code alone is insufficient. Run ASTK `inspect` or `show` directly for the failing package and dependency errors. |
| Docker | Verify daemon availability and your authorized user access with `docker info`. Use the project-approved launch environment. |
| Claude authentication | Run `claude auth status` and sign in with the account or provider approved for the optimization. |
| Agent System plugins | Check that Git is available and confirm that the enabled entry variant, skills, kernel registry and all three o11y plugins come from the intended checkout. Use `claude plugin list --json` locally. Reload the plugins or start a fresh session after installation. |
| GitHub authentication | Check `gh auth status --active --hostname github.com`. For interactive use, complete `gh auth login --web --hostname github.com`. For automation use a securely injected `GH_TOKEN` appropriate to the operation. SSH Git access and authenticated GitHub API access are separate checks. [GitHub CLI authentication](https://cli.github.com/manual/gh_auth_login) |
| Serena command or MCP | Install Serena from upstream or the [isolated Agent System recipe](../../env_mgr/recipes/serena.yaml). In the project, register the MCP server using the command below and check the selected server with `claude mcp get serena`. [Serena client setup](https://github.com/oraios/serena/blob/main/docs/02-usage/030_clients.md) |
| o11y MCP | Check the runtime prefix, active plugin and launch scope using the [o11y setup](../../o11y/README.md#install). For a live check, launch the main session with `AGENT_SYS_O11Y=true` and call `fleet_status`. |

```bash
claude mcp add serena -- serena start-mcp-server --context claude-code --project "$(pwd)"
```

## Verify the language server and fleet

Configure Serena for the pinned source tree and its language servers, for example a Python server for scheduler and model code and a C/C++ server with compile commands for native code. Keep the Serena state and cache in approved workspace directories, with an explicit `SERENA_HOME`. The health check writes its result in the selected project. Run it against a dedicated worktree.

```bash
serena project health-check "$ENGINE_WORKTREE"
```

In a live Claude session, verify the activated project and the successful symbol overview, definition lookup and reference lookup for one relevant serving function. Exercise these language-server operations after the MCP handshake. Verify that o11y reports the same main session and its registered child, and use the [o11y writer skill](../../tools/skill/agent-sys-o11y-writer/SKILL.md) to confirm that a real run start and end can be recorded and retrieved. Record a check as pending if the necessary project, allocation or session is unavailable.

The CPU smoke leaves GPU access, fabric, storage visibility, benchmark harness settings and role-specific concurrency to the [deployment and sweep workflow](../workflows/serving-optimization/procedure.md). For PD, use the [RDMA and Mooncake diagnostic](rdma.md) to inspect node and engine capabilities, verify GPU-memory traffic, and decide whether GEM-backed KV is applicable. Keep local diagnostic output in the authorized workspace and use the verdicts and sanitized failure summaries in shared reports.
