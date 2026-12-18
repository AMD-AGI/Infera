# Tasks and tools

**Tags** `scope:di` `goal:max-tput` `kind:index` `stage:all` `method:retrieval`

Start with the observations and the candidate causes in the [Graph](../graph/README.md).
Choose a task for its output and evidence boundary. The
[serving optimization workflow](../workflows/serving-optimization/README.md)
composes a baseline, repeated experiment and final validation in one native
Agent System package.

## Native task templates

| Task | What it produces |
| --- | --- |
| [Serving experiment](serving-experiment/README.md) | `serving_experiment_record`: a controlled serving run, actual configuration, result and evidence. |
| [AgentX experiment review](agentx_experiment_review/README.md) | `agentx_experiment_evidence`: audited sources, comparison classes, replayable arithmetic and a causal verdict within its measured scope. |
| [Source-backed research](research_report_task/README.md) | `research_report`: divided source reading, independent criticism and source locations. |
| [Decode benchmark tools](decode_bench_tool_build/README.md) | `decode_bench_tool`: validated fake-input, per-operator or in-process decode boundary. |
| [Calibrated server profiling](calibprof_server_profile/README.md) | `calibprof_server_profile`: live roles, ranks, symbols, unattributed events and trace scope. |
| [Kernel profiling](kernel_profiling/README.md) | `kernel_profile` and `decode_bench_sweep`: graph-on timing with corresponding shapes and load sweeps. |
| [GEMM retuning](gemm_retune/README.md) | `gemm_tuned_configs`: executed cells, candidate configuration lookup, engagement and serving check. |
| [Operator workset extraction](operator_workset_extraction/README.md) | `operator_workset`: real-distribution cases and a reference and timing contract. |
| [KernelForge optimization](kf_kernel_optimization/README.md) | `kernel_campaign_result`: workset search, independent remeasurement and serving integration. |
| [AgentX Web report](di_web_report/README.md) | `web_report`: a checked public Muse comparison rendered as portable HTML. |

[Export the task](../CONTRIBUTING.md#export-and-inspect-native-packages) to
your workspace. Use `astk inspect` and `astk show` on the exported package
with its documented parameters. Follow the
[task runner skill](../../tools/skill/agent-sys-task-runner/SKILL.md)
to prepare leaves, stage inputs and seal completed handoffs. Inspect the
actual GPU, engine and authorization boundary before starting a live run.
Some handoff commands replay only retained tables or validate their contract
on CPU.

## Tool procedures

| Tool | When to use it |
| --- | --- |
| [Wiki lookup](wiki-lookup/README.md) | Find diagnostics, causes, candidate solutions and evidence by tag or cause. |
| [Tooling preflight](tooling-preflight/README.md) | Check the installed Agent System, Docker and plugin environment before launching any run. |
| [Serving smoke](serving-smoke/README.md) | Check one curl completion and a fresh needle quickly after an effective configuration change. |
| [RDMA, Mooncake and GEM](rdma-mooncake/README.md) | Test capability, rail and GID, actual transport, device memory and registration. |
| [Queue residence](queue-residence/README.md) | Distinguish queue populations, rank load and residence at a measured operating point. |
| [Trace analysis](trace-analysis/README.md) | Analyze AgentX request cohorts, context, scheduler traces and timing boundaries. |

Find Tasks with diagnostic capabilities using the `role:diagnostic` tag
in the [tag index](../tags.md). Use the [diagnostic observation contract](diagnostic-observations.md)
for evidence shared across diagnostic Tasks. The Graph supplies cause and
solution relationships for reasoning over these observations.

See the [profiling and kernel catalog](TOOLS.md) for the evidence handoffs
and tool selection. The historical PD AgentX task contributes
[archived sources](../handoffs/_pd-archive/README.md) and individual handoffs.
Use the native serving workflow for a new study.

## License

The repository uses the [MIT License](../../../LICENSE). The retained
Infera Knowledge packages and source-derived copies keep the upstream
[Apache License 2.0](LICENSE.Apache-2.0). Retained third-party source
continues to use its own notices. The Web report program and native Wiki
workflows were authored in Infera and keep the provenance of their inputs.
