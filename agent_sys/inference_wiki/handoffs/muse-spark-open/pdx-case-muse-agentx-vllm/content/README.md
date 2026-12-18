# Muse aggregated vLLM AgentX port and exact versus approximate milestones

## Purpose

Index the vLLM transfer and point to the independent prefill, replay and host-stall findings.

## Tree position

- Parent: `root`.
- Children: `muse-vllm-exact-prefill`, `muse-vllm-swa-replay`, `muse-vllm-host-tier-stalls`.
- Edges: `analogue-of:case-muse-agentx-colocated`, `related:gap-analysis-vs-reference`.
- Tags: `agentx`, `muse`, `vllm`, `mi355x`, `layout:aggregated`, `aggregated`, `mix`, `vllm-port`, `host-kv`, `agentx-case`.

## Propose reason

The colocated SGLang case set a C58 throughput reference. Reproduce an appropriate vLLM draft and then test whether cache allocation or token cost explains the gap, while keeping response work comparable.

## How to run

Run `./items/command` from this content directory using Python with `jsonschema`. It validates the record and recomputes the CPU-side evidence. For a GPU reproduction, use the recorded environment and run controls below. Pin the image and harness before allocating a node. The original site launcher is an archival dependency.

Start from the pinned preview kit and the DSpark spec. Compare actual output length on matched turns. Use the host/no-host C58 pair for capacity and the matching r28/replay handoffs for attribution.

## Result

At C58 host CPU KV raised 7,901.0 to 45,529.0. The exact exthost stack r28 peaked at 51,516.7 uninstrumented. An approximate replay prototype delivered a 54,003.7 two-run mean and was accepted as a phase milestone. Neither measured mode achieved the local 57.57k SGLang C58 reference or 60k objective.

The table uses AgentX total tok/s/GPU. The selected rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `one-tib-host-tier` | 7,901.00 (1) | 45,529.00 (1) | +476.24% | directional | Same node, same C58 contract, opposite GPU halves. |
| `exact-to-approximate-milestones` | 51,516.70 (1) | 54,003.67 (2) | +4.83% | historical | Cross-node and different correctness boundaries; for phase context only. |

## Environment

See [recorded environment](items/env/environment.md) for image, workload and topology. Run regimes distinguish screen and official measurement, including legacy two-warmup data where relevant.

## Watch out

A patch-level exactness probe does not establish model quality under real acceptance. Main performance used a synthetic acceptance length. The gap comparison spans engines and draft kernels.

## Feed back

Transfer the question about reusable cache boundaries, then reproduce the target engine's path. Keep exact and approximate points side by side. Early platform recipe, batch cap, metadata and replay improvements answer different questions.

## Sources

The archive IDs below describe original evidence whose site paths are withheld. The retained run values, source locators and original file SHA-256 records are in `items/result/summary.json`. The included data records and matched-comparison replay work offline.

- `historical-archive/results.csv-a84ea83232d5`
- `historical-archive/results.csv-d3a8bfc6bbd9`
- `historical-archive/history.md-043af1132bef`
- `historical-archive/reproduce.md-84d3beba6f28`
- `historical-archive/environment.md-7e90218a5143`
