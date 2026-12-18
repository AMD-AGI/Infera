# Model and deployment intake

| Field | Record before launch | Decision it informs |
|---|---|---|
| I1 | Checkpoint, tokenizer, chat template, position/context rules, main and draft artifacts and revisions | Reply equivalence across runs |
| I2 | Layer groups, full and sliding attention, sparse routing, experts, KV heads and head dimensions | Cache layout, dispatch and portability |
| I3 | KV bytes per token, page/alignment/address limits, rank-local allocation, independent full/SWA/draft groups, host tiers | Effective capacity and the first pool that saturates |
| I4 | Per-rank weights, duplicated/gathered layouts, runtime scratch, graph and collective workspace | Usable memory, dtype gates, boot fit |
| I5 | Accelerator identifiers, NUMA and interconnect. Count all reserved accelerator work groups in throughput normalization | Placement and transfer budget |
| I6 | Engine, image digest, source/dependency revisions, launch flags, overlays, resolved defaults | Effective identity and migration boundary |
| I7 | Trace, dataset revision, client/harness, inter-turn schedule, seed, warmup definition, window | Workload contract |
| I8 | Speculative path, graph/eager engagement, accept policy or simulation value and separate quality gate | Scope of score and output claims |
| I9 | Legal layout options and architecture gates. Check TP-local KV heads and replication for DCP, shared vs split pools, engine support | Eliminate layouts that add collectives without reducing duplication |
| I10 | Expected context distribution, cache hit patterns, host/network cost, prefill/decode work and expected request rate | Initial bottleneck hypotheses and measurements |

For GQA, compute rank-local groups from actual placement and effective dtype. For other attention mechanisms, use their actual stored components. Include alignment and separate arenas when calculating total bytes. Validate with the allocator's logs. For PD, estimate the bytes actually sent per admitted request and link end-to-end transfer completions to both legs. For aggregated workloads, estimate work and residency of active and queued requests separately.

Inspect effective model/config and startup logs before importing a lever. An enabled command-line flag can be rejected or mapped to a fallback by a graph, draft, model-specific hook or shape gate.

Read the [model intake handoff](../../../../glm-5-2/model-intake/README.md) and the [detailed GLM-5.2 source](../handoffs/glm52-case-study/items/references/model-intake.md) for the historical commands, values, incidents and I1–I10 numbering. The [serving workflow](../../../../../workflows/serving-optimization/README.md) governs intake for a new study.
