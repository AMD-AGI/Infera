# Tag index

**Tags** `scope:di` `goal:max-tput` `kind:index` `stage:all` `method:retrieval`

Context tags are literal `dimension:value` tokens. Combine dimensions to retrieve a
set of candidate cause/solution relationships, then read the mechanism and applicability checks
before choosing an experiment. Run these commands from the Infera checkout root.

```sh
python3 agent_sys/inference_wiki/utils/find.py agent_sys_type:task role:diagnostic
python3 agent_sys/inference_wiki/utils/find.py kind:route stage:d bottleneck:capacity
python3 agent_sys/inference_wiki/utils/find.py agent_sys_type:handoff model:glm-5-2 attention:dsa main-kernel:sparse-mla
python3 agent_sys/inference_wiki/utils/find.py --any method:pp method:dcp
python3 agent_sys/inference_wiki/utils/find.py --list-tags
```

The default query requires every supplied tag. `--any` matches at least one.
Each result points to a file or section in the Wiki. The lookup reads
canonical entries, tagged catalogs, active workflow reference pages and
prompts, plus relationship records directly. Access archived evidence through
canonical Handoff pages and blank templates through the [entry templates](templates/).
Search adjacent roles separately when a bottleneck crosses boundaries. For example, prefill
scheduling and KV transfer can affect both decode preallocation and the
prefill outbound queue.

| Dimension | Contents | Examples |
| --- | --- | --- |
| `scope`, `goal`, `workload` | Deployment context, objective and workload | `scope:di`, `goal:max-tput`, `workload:agentic` |
| `kind` | Entry or relationship type | `kind:prompt`, `kind:workflow`, `kind:route`, `kind:tool`, `kind:task`, `kind:handoff`, `kind:index`, `kind:wiki` |
| `role` | Reusable Task capability | `role:diagnostic` |
| `quality` | Validated evidence scope | `quality:operator-validated` |
| `evidence` | Evidence availability or origin | `evidence:handoff-missing`, `evidence:historical` |
| `cause` | Stable cause ID, generated for each relationship | `cause:kernel-hotspot-cost` |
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
tags on relationships that have a narrower applicability.

Use `quality:operator-validated` for an effective operator change with
measured operator-level correctness and performance. Serving efficacy
requires its own applicable end-to-end evidence.

Use `role:diagnostic` on Tasks that supply observations or discriminating
measurements for Graph relationships. Keep the applicable `main_propose`
and context tags alongside this capability tag.

Add model, attention and MoE tags to model examples when the model or
serving path supports the classification. Add `main-kernel` tags for
kernels with supporting observations. Repeat a dimension for several
applicable values. The default query requires every supplied value,
including multiple values from the same dimension.

The public Graph contains verified effective solutions. Keep untested
proposals and their source context in the private review. Each admitted
positive experience can include its own context tags and links to
original evidence. Overall ranking is a consumer operation.

Use `evidence:handoff-missing` for an admitted, experimentally demonstrated
experience whose original deployment record or full Handoff is unavailable.
The relationship carries the tag whenever any of its experiences does.
The [recovery inventory](graph/missing-handoffs.json) identifies the missing
material and available source. `unverified_by_experiment` indicates an
untested or experimentally unverified idea in the private review collection.
The two labels express independent evidence properties.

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
existing dimensions. Give every cause/solution relationship a stable ID,
its diagnostic and action Task references, evidence sources, observable
signals and scoped experience ratings.
