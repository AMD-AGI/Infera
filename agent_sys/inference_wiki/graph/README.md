# Inference optimization decision graph

**Tags** `scope:di` `goal:max-tput` `kind:index` `stage:all` `method:knowledge-graph` `method:bottleneck-localization`

The graph starts with the original PD handbook's outline, typed influences,
analogy, trade-off and evidence rows. It adds decision routes and the
reviewed extension records for Muse and DeepSeek-V4.1. Use the graph after
each [optimization round](../workflows/serving-optimization/procedure.md#5-repeat-the-experiment-and-optimization-loop).

## Choose the lookup that fits the question

| Question | Lookup |
| --- | --- |
| What could cause this symptom and what test separates the causes? | `route.py decide` searches the diagnostic routes. `route.py show` expands a route into observations, competing predictions, a first test and a promotion gate. |
| Where did the original measurement come from and what else affected it? | `route.py sources` searches evidence nodes. `route.py show` resolves the package or source section. `route.py neighbors` shows the typed relations around a node. |
| Which concrete variants have already been tried? | `paths.py` searches the structured attempt rows by topic, tag, verdict or setting. The row preserves the exact scope and links to its source nodes. |
| How do I run the tool or find other examples for the same model and operator? | `find.py` searches tagged Wiki entries, including `agent_sys_type` and `main_propose`. Open the matching model walkthrough or tool protocol for commands, scope and checkpoint criteria. |

The [ASTK task packages](../tasks/README.md) encode an execution graph of
task leaves and validated handoff kinds. A knowledge-graph node may resolve
to a handoff produced by one of those leaves. The [historical PD archive](../handoffs/_pd-archive/README.md)
provides the base outline, typed relationships and evidence behind many
current routes.

```bash
python3 agent_sys/inference_wiki/tools/route.py decide stage:d bottleneck:capacity
python3 agent_sys/inference_wiki/tools/route.py show decode-kv-or-step-rate
python3 agent_sys/inference_wiki/tools/route.py sources model:deepseek-v4-1-flash engine:sglang method:profiling
python3 agent_sys/inference_wiki/tools/route.py neighbors dcp-pack-fix
python3 agent_sys/inference_wiki/tools/route.py show dsv41-calibprof-c320-decode
```

A decision record carries observations, competing explanations, a
discriminating experiment, a keep/reopen gate and links to source evidence.
Source nodes keep their original IDs. `route.py show` tracks a specific
handoff first and falls back to an ancestor or the full handbook table when
a subnode was recorded inline. It identifies direct, inherited, source-map,
held and skill references. A held source links to the public summary and
states that the original handoff is unavailable here. Bundled public
skills open their own `SKILL.md`. `route.py sources` labels other reference
types next to the title, with the pathname in the third column.
A direct handoff opens its canonical Wiki entry. Its primary evidence
declares the model, engine and other measured context. An inline node keeps
its own context instead of copying
the tags of an ancestor or a general chapter linked for reading. Separate
values describe an explicit cross-layout comparison.
A source row is a historical observation.
Its measured value is scoped by the corresponding run, comparison,
quality status and publication tier.

Native ASTK search finds canonical public handoffs and executable local
packages without a configured knowledge remote. Guide-only task pages
remain searchable by tags.

```bash
python3 agent_sys/tools/skill/lib/astk.py remote search --no-sync --type handoff dsv41-calibprof-c320-decode
python3 agent_sys/inference_wiki/tools/find.py agent_sys_type:handoff main_propose:inprocess
```

| Graph file | Meaning |
| --- | --- |
| [handbook.json](handbook.json) | Recovery of the displayed source outline, node tables and edges. Hierarchy is available as `part-of`. Multi-target table rows expand to separate relations. Inline table targets and external skills remain resolvable as source references. |
| [supplement.json](supplement.json) | Follow-on handoffs and methodology notes from the wider KB review, with explicit references for held sources. It also records the calibrated Muse profiler relationships stated in the source map's inline cross-links. Cross-layout evidence is explicitly tagged. |
| [decisions.json](decisions.json) | Expert routes that consume the above evidence and make an experiment choice. |
| [paths.json](paths.json) | Original GLM-5.2 lever and variant rows plus separately classified context and negative experiment views. |
| [Original knowledge map](../handoffs/_pd-archive/assets/handbook/references/knowledge-map.md) | Full annotated source and area tables. The original upstream graph counts refer to its historical snapshot. This machine representation reflects the available emitted tables, related links and hierarchy. |

Edges are directed unless their relation is `related`. Edges such as
`requires`, `blocks`, `trades-off`, `relieves`, `measures`,
`analogue-of` and `qualifies` are distinct. Treat a prerequisite as a
compatibility check. An analogy identifies a hypothesis to test, with its
own source context and experiment. A negative hazard leads to a
[different correctness branch](paths/correctness.md).

The [coverage audit](coverage.md) explains each JSON count, deduplication,
private task and handoff dispositions, and held material.
Use the [optimization path catalog](paths/attempts.md) and its
`tools/paths.py` queries for measured and proposed variants from the full
historical lever tables. Use the [cross-layout attempt catalog](paths/other-attempts.md)
to examine the selected Muse, DeepSeek-V4.1 and router experiment arms
against their respective controls.

## Follow a decision through another round

A D prealloc tail with one rank near KV-full starts at
`decode-kv-or-step-rate`. Follow `router-r2-decode-demand` to the historical
rank imbalance and measure per-rank pending tokens. If a demand-policy arm
reduces prealloc but raises transfer wait, move to `kv-wait-or-wire`; use
`transfer-metric-semantics` before interpreting the wire. A transport fix
that exposes a worse D step reopens `collective-or-compute` or
`choose-the-cheapest-profile`. Run a new cliff bracket before assigning
the next bottleneck. Record the feedback as a typed edge and a handoff.
The [worked queue analysis](../tools/diagnosis.md#check-the-archived-glm-52-result)
shows how to compare Little's law residence estimates with client timings
on a recorded operating point.

For a concrete second branch, suppose decode transfer wait grows while the
wire stays quiet. Open `kv-wait-or-wire` and compare when P completes,
when the sender starts packing and when Mooncake posts the transfer. An
original GLM-5.2 case attributed 91% of send time to the GPU pack step.
Follow the recorded DCP pack attempt and inspect its prerequisites before
changing rail or transport settings. If allocation headroom instead drops
only after registration, follow `rdma-registration-double-charge` and run
the [Mooncake and GEM preflight](../tools/rdma.md#reuse-the-gem-evidence-within-its-hardware-boundary). The [GLM-5.2 KV case
book](../handoffs/by-model/glm52/kv-and-routing.md) gives the comparisons and controls.

```bash
python3 agent_sys/inference_wiki/tools/route.py show kv-wait-or-wire
python3 agent_sys/inference_wiki/tools/route.py neighbors dcp-pack-fix
python3 agent_sys/inference_wiki/tools/paths.py list dcp-pack-fix --topic kv-transfer
python3 agent_sys/inference_wiki/tools/route.py show rdma-registration-double-charge
```

The same loop applies to a decode kernel. Start from
`choose-the-cheapest-profile` or `dsv41-capture-window-coverage`. Use the
[Forge coverage and tool selection](../tools/forge-readiness.md) to choose a
measurement boundary, then follow the [DeepSeek-V4.1 Flash example](../handoffs/by-model/deepseek-v4-1-flash/README.md)
from live evidence through workset capture, replay and serving A/B. Query
the actual SGLang engine for the DeepSeek handoffs. The [GEMM retune
case](../tasks/gemm_retune/assets/examples/dsv41-gemm-retune-nightly/README.md)
records a rejected W32X32 JSON retune in Tool 3. The later
[Forge campaign](../tasks/kf_kernel_optimization/assets/examples/dsv41-decode-kf-campaign/README.md)
records separate serving comparisons for the integrated kernels.
Record a new observation and re-sweep before assigning the next bottleneck.

## Add an evidence record

1. Put the source evidence through [experiment review](../workflows/reference/evidence.md)
   and preserve its exact context. Pick a stable source ID and a scope,
   role, bottleneck, engine, layout, method and confidence where applicable.
2. Maintain the original source record as a handoff, task or inline
   source note. Link the public location and state the reproducibility gate.
3. Add meaningful typed edges. If extending the source handbook, regenerate
   with `python3 agent_sys/inference_wiki/tools/build_graph.py`. Validate
   resource references and decision evidence IDs with
   `python3 agent_sys/inference_wiki/tools/route.py check`.
