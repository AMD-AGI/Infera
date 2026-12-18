# Inference E2E Speedup Wiki

**Tags** `scope:di` `goal:max-tput` `kind:wiki` `stage:all` `workload:agentic`

Improve end-to-end inference performance, primarily with separate prefill and
decode pools. Compare throughput per provisioned accelerator at the agreed
arrival pattern, goodput, latency and quality gates. Use the measured critical
path to decide which change and comparison should come next.

The [architecture and design principles](DESIGN.md) and [incremental
maintenance protocol](MAINTENANCE.md) define the agreed contract for the
Wiki, including solution-owned routing and individual experience ratings.
The public collection admits experimentally demonstrated effective
optimizations with applicable correctness evidence and includes their
necessary controls and successful reusable diagnostic procedures.

| What you need | Where to start |
| --- | --- |
| A run to inspect or reproduce | [Handoffs and examples](handoffs/README.md) preserve run conditions, results, reproduction and limitations. Browse by [model](handoffs/by-model/README.md) or an exact handoff ID. |
| One repeatable operation | [Tasks and tools](tasks/README.md) give inputs, execution, acceptance and links to all known examples. Tool tasks may include reusable utilities and examples of their operation. |
| A sequence of decisions and actions | [Workflows](workflows/README.md) define native multi-task packages. Start with [serving optimization](workflows/serving-optimization/README.md), or follow the [DeepSeek-V4.1 C320 decode-kernel workflow](workflows/dsv41-c320-decode-kernels/README.md). |
| Candidate causes and next experiments | The [knowledge graph](graph/README.md) connects observations, candidate causes, reusable diagnostic Tasks and executable solutions. Consult the proposed actions, controls and individual supporting experiences. |
| Standing operating instructions | [Prompts and mission templates](prompts/README.md) cover evidence, delegation and correctness. |
| A contribution that needs classification | [Unclassified](unclassified/README.md) is the review queue. |

For a serving study, set the objective and budget, establish a profiler-off
baseline and bracket the throughput cliff. Follow the serving workflow's
experiment loop and consult the graph after each measured change. Choose a
task that discriminates the current hypotheses, use its handoffs to match the
controls, and qualify the selected stack. Run the quick completion and needle
during iteration. Use the strict native-acceptance suite at milestones and
the final evaluation. [Serving validation](workflows/reference/validation.md)

[Export a task or workflow](CONTRIBUTING.md#export-and-inspect-native-packages)
to your workspace before running it with Agent System. The
[authoring and usage guide](CONTRIBUTING.md) defines the Wiki templates,
tags and merge procedure. The [revision ledger](versions.json) records the source
review cutoff and cumulative adopted Knowledge PRs. The [coverage
audit](graph/coverage.md) records the retained and held source inventory.
