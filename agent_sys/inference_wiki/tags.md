# Tag index

**Tags** `scope:di` `goal:max-tput` `kind:index` `stage:all` `method:retrieval`

Tags are literal `dimension:value` tokens. Combine dimensions to retrieve a
set of candidate paths, then read the mechanism and applicability checks
before choosing an experiment. Run these commands from the Infera checkout root.

```sh
python3 agent_sys/inference_wiki/utils/find.py kind:path stage:d bottleneck:capacity
python3 agent_sys/inference_wiki/utils/find.py kind:example model:glm-5-2 attention:dsa main-kernel:sparse-mla
python3 agent_sys/inference_wiki/utils/find.py --any method:pp method:dcp
python3 agent_sys/inference_wiki/utils/find.py --list-tags
```

The default query requires every supplied tag. `--any` matches at least one.
Each result points to a file or section in this guide. Search adjacent roles
separately when a bottleneck crosses boundaries. For example, prefill
scheduling and KV transfer can affect both decode preallocation and the
prefill outbound queue.

| Dimension | Contents | Examples |
| --- | --- | --- |
| `scope`, `goal`, `workload` | Deployment context, objective and workload | `scope:di`, `goal:max-tput`, `workload:agentic` |
| `kind` | Item's purpose | `kind:prompt`, `kind:workflow`, `kind:path`, `kind:tool`, `kind:example`, `kind:task`, `kind:handoff` |
| `stage` | Leg or control boundary | `stage:p`, `stage:d`, `stage:kv`, `stage:router`, `stage:all` |
| `bottleneck` | Resource or behavior suggested by evidence | `bottleneck:capacity`, `bottleneck:cpu`, `bottleneck:kernel`, `bottleneck:load-balance`, `bottleneck:kv-transfer`, `bottleneck:communication`, `bottleneck:scheduling`, `bottleneck:correctness` |
| `method` | Intervention or analysis technique | `method:tp`, `method:ep`, `method:dpa`, `method:dcp`, `method:pp`, `method:profiling` |
| `deployment`, `engine`, `model`, `arch`, `hardware` | Applicable setup, implementation, checkpoint family, model architecture or platform | `deployment:cross-node`, `engine:sglang`, `model:glm-5-2`, `arch:moe`, `hardware:mi355x` |
| `attention` | Attention mechanism supported by the example's model or examined path | `attention:dsa`, `attention:mla`, `attention:swa`, `attention:csa2`, `attention:gated-deltanet` |
| `moe` | Expert structure of the model used in the example | `moe:routed`, `moe:none` for a dense model |
| `main-kernel` | Major kernel named in a trace, targeted ablation or workset | `main-kernel:sparse-mla`, `main-kernel:dsa-indexer`, `main-kernel:vocab-softmax` |

DI covers designs that place prefill and decode in separate serving workers.
Use `stage:p` for prefill and `stage:d` for decode. `stage:all` denotes
workflow-wide guidance and is an exact tag in search. Prefer precise stage
tags on paths that have a narrower applicability.

Add model, attention and MoE tags to model examples when the model or
serving path supports the classification. Add `main-kernel` tags for
kernels with supporting observations. Repeat a dimension for several
applicable values. The default query requires every supplied value,
including multiple values from the same dimension.

## Evidence labels

| Label | What a reader can infer |
| --- | --- |
| Public measured result | A cited public run reported the value for its stated configuration and benchmark. Check the repeats and correctness boundary before using it as a prior. |
| Public runnable example | The linked source provides a launch or replay procedure. Verify local dependencies and current support before using it to make a measurement. |
| Illustrative fixture | Authored data or a synthetic workload tests the method or tooling. Its values carry no serving claim. |
| Unmeasured for this setup | The mechanism is a hypothesis. Run the stated test and preserve the outcome and uncertainty. |

## Add or update an item

Place a single physical `**Tags**` line beneath the item's Markdown heading.
Add scope, goal, kind and every directly relevant stage, bottleneck and method.
Add engine, model, architecture, hardware and deployment tags for real
applicability limits. Use lowercase kebab-case and keep shared vocabulary for
existing dimensions. Give every optimization card a stable heading,
an evidence label, a source or reproduction route, and the signals that tell
a reader when to choose a different path.
