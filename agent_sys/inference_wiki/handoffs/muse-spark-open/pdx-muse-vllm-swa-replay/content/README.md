# Muse vLLM replay-on-SWA-cut throughput and exactness boundary

## Purpose

Preserve the accepted approximate milestone with its independent exactness and attribution limits.

## Tree position

- Parent: `case-muse-agentx-vllm`.
- Children: None.
- Edges: `related:muse-fooww-prefix-reuse`, `depends-on:muse-vllm-exact-prefill`, `related:correctness-gates`.
- Tags: `agentx`, `muse`, `vllm`, `mi355x`, `layout:aggregated`, `aggregated`, `mix`, `swa`, `prefix-reuse`, `approximate-replay`, `correctness`.

## Propose reason

The hybrid cache could retain full-attention KV while an SWA group forced the runnable hit to an earlier cut. The first diagnostic overcounted a c_hole artefact. Exact slack/retention changes did not materially recover reuse, so the series tested approximating the missing window by partial replay.

## How to run

Run `./items/command` from this content directory using Python with `jsonschema`. It validates the record and recomputes the CPU-side evidence. For a GPU reproduction, use the recorded environment and run controls below. Pin the image and harness before allocating a node. The original site launcher is an archival dependency.

Run AB/BA at C58 on the same node and GPU half with 1 TiB host tier. Compare switch-off and same-prompt exactness, record replay vs host recovery branch, and keep throughput and correctness separate.

Archived input: [`replaycut_full.patch`](items/code/replaycut_full.patch). The summary records the original SHA-256. The public copy renames the diagnostic modules and opt-in variables to a neutral namespace.

## Result

The replay arm averaged 54,003.67 vs 49,707.91 (+8.64%). The later controlled replay probe saw KL up to 0.025 and top-1 unchanged in 6/6 short cases. The original short host-extend branch can also be inexact. Exact hostonly mode passed its scoped probe and had inconclusive throughput. In a later scored-window sample, SWA cuts accounted for ~82% of excess above theoretical misses.

The table uses AgentX total tok/s/GPU. The selected rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `r28-replay-ab-ba` | 49,707.91 (2) | 54,003.67 (2) | +8.64% | matched | Same node/half, C58, 1 TiB host tier; AB then BA. |
| `exact-hostonly` | 49,698.49 (2) | 46,570.29 (2) | -6.29% | directional | One hostonly arm suffered a recompute storm; inconclusive. |

## Environment

See [recorded environment](items/env/environment.md) for image, workload and topology. Run regimes distinguish screen and official measurement, including legacy two-warmup data where relevant.

## Watch out

The 2×512 GiB and no-host regimes have different baseline behavior. The small correctness probe does not represent a quality gate for the workload. A workload-level evaluation supported by real acceptance would be a separate step.

## Feed back

Use this as an approved approximate phase milestone and an exactness counterexample. If exact outputs are required, inspect all SWA groups at admission and test whether eviction or lookup explains partial host windows before adopting a change.

## Sources

The archive IDs below describe original evidence whose site paths are withheld. The retained run values, source locators and original file SHA-256 records are in `items/result/summary.json`. The included data records and matched-comparison replay work offline.

- `historical-archive/results.csv-d3a8bfc6bbd9`
- `historical-archive/experiments.md-88fc1e958502`
- `historical-archive/fmiss_analysis.md-443505ee1454`
- `historical-archive/reproduce.md-84d3beba6f28`
- `historical-archive/environment.md-7e90218a5143`
