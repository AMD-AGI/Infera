# Muse vLLM host-tier stall accounting and LRU tail fix

## Purpose

Quantify exposed host scheduling idle and scope the LRU improvement.

## Tree position

- Parent: `case-muse-agentx-vllm`.
- Children: None.
- Edges: `related:muse-vllm-swa-replay`, `related:storage-host-limits`, `related:measurement-discipline`.
- Tags: `agentx`, `muse`, `vllm`, `mi355x`, `layout:aggregated`, `aggregated`, `mix`, `host-kv`, `scheduler-stall`, `lru`, `recompute-storm`.

## Propose reason

Host KV protected C58 from massive recompute, but r28 showed long scheduling gaps. Separate exposed GPU idle from CPU time that overlaps the GPU, and test whether LRU heap compaction induces those gaps.

## How to run

Run `./items/command` from this content directory using Python with `jsonschema`. It validates the record and recomputes the CPU-side evidence. For a GPU reproduction, use the recorded environment and run controls below. Pin the image and harness before allocating a node. The original site launcher is an archival dependency.

Instrument both schedule/connector CPU time and the exposed gaps between GPU steps. Match r28, LRU split and LRU split + GC adjustment on the same node. Align low scores to per-minute computed prompt work.

## Result

One host-tier profile measured 318.8 s of exposed GPU idle in the scored hour. LRU splitting removed 54 compactions totaling 110.6 s in the paired instrumented baseline. Throughput gains were small and variable. GC adjustment regressed. A nominal repeated point moved from 40.16k to 51.39k as a recompute storm disappeared.

The table uses AgentX total tok/s/GPU. The selected rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `split-lru-hd3` | 49,496.07 (1) | 50,868.73 (2) | +2.77% | matched | Same node and instrumented config; two candidate replicates. |
| `gc-adjustment` | 51,025.59 (1) | 49,853.75 (1) | -2.30% | directional | Same session, one per arm. The GC change bundles gen2 threshold and chunk untracking. |
| `storm-replication` | 40,162.93 (1) | 51,391.70 (1) | +27.96% | directional | Same config. Disagreement quantifies uncontrolled run variation. |

## Environment

See [recorded environment](items/env/environment.md) for image, workload and topology. Run regimes distinguish screen and official measurement, including legacy two-warmup data where relevant.

## Watch out

Connector CPU spans overlap other work. The exposed idle bound is a separate measurement and cannot be summed with nested CPU spans. No-host is a useful diagnostic control with far more GPU recompute.

## Feed back

Keep the exact-order LRU work for stall removal and regression prevention. Preserve the throughput claim as neutral within run variability. Treat the long cache-recompute storm as a separate mode and retain its measured row.

## Sources

The archive IDs below describe original evidence whose site paths are withheld. The retained run values, source locators and original file SHA-256 records are in `items/result/summary.json`. The included data records and matched-comparison replay work offline.

- `historical-archive/results.csv-d3a8bfc6bbd9`
- `historical-archive/experiments.md-88fc1e958502`
- `historical-archive/first_run_storm.md-5c767f1185c5`
- `historical-archive/reproduce.md-84d3beba6f28`
- `historical-archive/environment.md-7e90218a5143`
