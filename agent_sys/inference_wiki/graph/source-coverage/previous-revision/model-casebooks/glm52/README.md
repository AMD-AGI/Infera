# GLM-5.2 optimization casebook

**Tags** `scope:di` `goal:max-tput` `kind:index` `workload:agentic` `model:glm-5-2` `hardware:mi355x` `arch:moe` `arch:dsa` `engine:sglang` `engine:vllm` `engine:atom` `stage:p` `stage:d` `stage:kv` `stage:router` `method:retrieval` `method:mtp` `bottleneck:load-balance` `attention:dsa` `attention:mla` `moe:routed` `main-kernel:sparse-mla` `main-kernel:dsa-indexer` `main-kernel:aiter-gemm`

These cases cover long-context AgentX serving on MI355X. The historical progression starts with SGLang TP4/DP4 on one node, follows separate teams testing placement, cache locality and overlap, and ends with distinct SGLang P8D8, vLLM P4D4 and ATOM 4P4D branches. The workload, denominator, acceptance mode and quality evidence in one branch apply to that branch. Use the closest measured control when deciding which experiment to run.

## Start with the symptom

| Observation in a clean replay | Next discriminator | Casebook chapter |
|---|---|---|
| Per-chip throughput rises while absolute completions fall after removing a GPU group | Keep arrivals, context bins and cache policy fixed. Sweep nearby concurrency for each shape and record both absolute and per-chip throughput plus p90 TTFT and TPOT. | [Workload, layouts and engines](workload-and-layouts.md) |
| P pending tokens and TTFT rise, while D still has free slots | Compare PP serial stages, reuse and prefill balance per rank. Separate cold from warm runs. | [Workload, layouts and engines](workload-and-layouts.md), [KV capacity, locality and transport](kv-and-routing.md) |
| D preallocation or transfer wait rises at the throughput knee | Split admission, send queue, pack and network times. Inspect receive KV occupancy and rail deltas in the same interval. | [KV capacity, locality and transport](kv-and-routing.md) |
| D step grows while admission/transfer stay stable | Identify target verify, draft decode and draft extend in a live graph. Extract their issued shapes and run a fake-input or in-process discriminator. | [Decode operators, speculation and graphs](decode-operators.md) |
| Noisy repeats, suddenly slower ITL, or a configured backend is absent from the trace | Confirm image, overlay, model weights, loaded backend and warm-up before attributing a performance change. | [Trial controls and promotion](trial-controls-and-promotion.md) |
| A score passes the performance threshold, but an endpoint or cache can return bad output | Use `curl` and one needle per trial, then run change-specific strict checks on milestones and the final stack. | [Trial controls and promotion](trial-controls-and-promotion.md) |

## Follow the decisions in the graph

From the Infera checkout, enter by the symptom. Read the competing
explanations and the linked source before reproducing its comparison.

```sh
python3 agent_sys/inference_wiki/utils/route.py diagnostics --tag model:glm-5-2
python3 agent_sys/inference_wiki/utils/route.py candidates --tag model:glm-5-2 --tag stage:kv
python3 agent_sys/inference_wiki/utils/route.py candidates --tag model:glm-5-2 --tag bottleneck:kernel
```

Find the recorded variants and controls in the
[lever catalog](../../paths/attempts.md). Use the
[public SGLang 1P1D deployment](deployment.md) to check the launch and
transport before the first matched baseline comparison.

## Evidence and reading order

- [Historical run sequence](tuning-history.md) records what changed during the original SGLang work. The casebook groups results by decision and includes the parallel tracks, portability recipes, useful failures and late experiments.
- [PD historical evidence](../../../../../handoffs/_pd-archive/README.md) preserves the handbook, commands, results and cross-links. Use the source for exact launch knobs, concurrency points, comparator identifiers and known gaps.
- [P8D8 GEM allocator evidence](../../../../../handoffs/glm-5-2/glm52-p8d8-gem-kv/README.md) preserves the allocation probe, score log and independently recorded real-acceptance gate with a CPU-verifiable archive.
- [Kernel workset and counters](../../../../../handoffs/_pd-archive/assets/handbook/handoffs/workset-glm52-decode/README.md) are the bridge from a slow GLM-5.2 service phase to a concrete operator experiment.

### Applicability

GLM-5.2 uses DeepSeek sparse attention with an indexer and a top-k sparse MLA path, Mixture of Experts, and a draft layer for MTP. On the measured MI355X stacks, target MoE used MXFP4, the draft path used BF16 in the cited decode profiles, and KV-cache format and layout depended on the engine build. For transfer changes, check compatibility on both ends and confirm whether index K is sent alongside MLA KV. For operator work, record TP, EP, attention DP, DCP, graph batch/padding and MTP steps on the D leg. An EXTEND-shaped target verifier can use a different backend from one-token decode. Start with the engine logs and traces for the actual model and stack. [Model intake](../../../../../handoffs/_pd-archive/assets/handbook/handoffs/model-intake/README.md) · [Profiled phase anatomy](../../../../../handoffs/_pd-archive/assets/handbook/handoffs/profile-decode-side-prefill-shapes/README.md) · [KV byte accounting](../../../../../handoffs/_pd-archive/assets/handbook/handoffs/decode-kv-capacity/README.md)

The tables preserve both measured improvements and negative or incomplete trials. A paired result keeps the stated controls for its own comparison. A reported peer result retains its source attribution. A simulated acceptance score compares serving capacity at a specified acceptance length, while the paired real-acceptance evidence checks the actual model behavior. Use probe and void rows to choose a diagnostic, and reserve deployment conclusions for runs with their required controls and gates.
