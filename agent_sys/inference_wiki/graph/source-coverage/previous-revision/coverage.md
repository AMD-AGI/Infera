# Graph, task and handoff coverage

**Tags** `scope:di` `goal:max-tput` `kind:index` `stage:all` `method:source-review` `method:knowledge-graph`

Counts describe different units. Graph nodes are mechanisms, methods,
historical cases and evidence pointers. A typed relationship connects
two nodes. An optimization path is a lever or recorded variant in the
source tables. An executable task has an ASTK manifest. A handoff is
evidence packaged for reuse.

## Graph files

| JSON file | Count | Why the count has that meaning |
| --- | --- | --- |
| [handbook.json](handbook.json) | 210 nodes, 436 relationships | Reconstructed from the source outline and displayed tables, including 200 parent-child relationships, 80 related links and other typed edges. Grouping, inline reference and skill targets have IDs even when they lack their own handoff. Multi-target cells become individual edges. |
| [supplement.json](supplement.json) | 22 node rows, 23 relationships | Adds evidence from other layouts and pending releases. Ten rows refine existing handbook IDs, including four held Muse sources with public summary references. |
| [decisions.json](decisions.json) | 23 decision routes | Each diagnosis uses evidence nodes, ranks competing hypotheses and prescribes a first experiment. The DeepSeek routes identify the SGLang engine and preserve the measurement and dispatch boundaries of the source. |
| [paths.json](paths.json) | 172 primary variant rows across 17 topics, 57 context rows, 34 case-ledger rows | The supporting rows cover 13 recaps, nine quality hazards, 14 enablers, eight measurement confounds and 13 follow-ups. The case ledger may repeat primary variants. |

The merged evidence graph has **222 unique node IDs and 459 relationships**.
Its 23 decision routes and 172 GLM-5.2 primary path rows link to these nodes.
The [cross-layout attempt catalog](paths/other-attempts.md) enumerates
86 Muse, DeepSeek-V4.1 and router comparisons against their own controls.
It uses a separate count because the source projects have different row
granularity and some cases overlap the GLM-5.2 references.
The [historical source map](../../../handoffs/_pd-archive/assets/handbook/references/knowledge-map.md)
describes an earlier 168-node, 224-edge, 87-handoff graph. The source
repository contains that Markdown representation and later extensions.
The generating source's `tree.final.json` was unavailable in the
versioned repository. The public graph counts the recoverable tables
and outline, with the rules above.

Run `utils/build_graph.py --check`, `utils/route.py check`,
`utils/build_paths.py --check` and `utils/paths.py stats` under
`agent_sys/inference_wiki/` to verify the counts and references.

## Task and handoff disposition

The baseline census uses the reviewed private main snapshot, with its
selected nine open proposals considered separately. Duplicate names
across tiers describe the same evidence record. See the [version history](../../../versions.json)
for later proposals adopted by the Wiki.

| Source unit | Private metadata rows | Public projection |
| --- | ---: | --- |
| Tasks | 9 | Eight source packages are runnable in the task collection, which also includes a derived Web-report task. The ninth source task, PD AgentX tuning, provides [historical evidence](../../../handoffs/_pd-archive/README.md) and informs the [serving optimization workflow](../../../workflows/serving-optimization/README.md). |
| Draft handoffs | 122 | 108 via the historical PD archive, 8 standalone, 6 held or represented by another published example. |
| Staging handoffs | 7 | 5 selected tool archives from their proposed release heads and 1 standalone router affinity proposal. One environment example is held outside this collection. |
| Release handoffs | 2 | The GLM DPA kernel integration package. One environment example is held outside this collection. |
| Standalone handoff total | 131 tier rows, 130 names | 123 source names have a direct package projection, covering 123 of the tier rows. The 8 held tier rows correspond to 7 names. |

The Wiki and offline ASTK index expose 133 canonical handoff entries.
Of those, 128 cover 154 baseline artifact locations with overlapping copies across
113 historical PD handoffs, 31 specialized tool or kernel archives and
10 standalone payloads. The original result, evidence class, replay
requirements and withheld payload details live with each primary record. The
[C320 workflow](../../../workflows/dsv41-c320-decode-kernels/README.md) adds five
selected handoffs from Knowledge PR 22. That revision also adds the primary
serving workflow. The Wiki now has 14 task and tool entries and two native
workflows.

## What remains out of the public collection

| Source material | Disposition |
| --- | --- |
| Environment smoke and the single environment report in both staging and release | Setup precedents. The public hello-world package and guide preflight already exercise the environment roles. |
| Qwen sampler workset record | Represented by the existing public one-kernel example. The private standalone copy stays in its source scope. |
| One Muse C40 calibrated-profiler standalone | Its methodology and observation remain in the source map and profiler task. The public workload-specific calibrated package is the selected DeepSeek-V4.1 C320 projection. |
| Three Muse TP8 standalone artifacts | The retained source map records the capacity, SDMA restart and kernel-composition observations. Their separately sealed TP8 payloads were held in this pass. TP4 and vLLM cases have independent promoted artifacts. |
| Site dependencies, raw traces and external captures | Retain digest, observed results, verification logic and relevant acquisition requirements where available. Driver or site-specific launch credentials, unlicensed binaries and unreviewed raw data remain with their source. |

GLM-5.2 has 110 directly identified standalone source records using
the model name, source tags or recorded model context. One, the
P8D8 GEM/KFD registration case, previously lacked a direct public
artifact. Its published projection now joins the other 109. The
original experimental coverage was largely buried inside the
handbook. The [GLM-5.2 case book](../../../handoffs/by-model/glm52/README.md) and
[172-row path catalog](paths/attempts.md) give separate access to
the model's performance chronology, exact levers and negative results.

See the [full source review](../../../workflows/reference/reviewed-evidence.md) for
the treatment of pending proposals and the validation boundaries.
