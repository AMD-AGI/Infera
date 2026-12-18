# Muse TP4 cache-by-concurrency interaction and C58 operating point

## Purpose

Show why restoring SWA reuse changed the concurrency choice and which policies failed at the new stage.

## Tree position

- Parent: `case-muse-agentx-colocated`.
- Children: None.
- Edges: `depends-on:muse-fooww-prefix-reuse`, `related:muse-ep4-expert-placement`, `feeds:muse-tp4-prefill-pipeline`, `feeds:muse-tp4-c58-public-sweep`.
- Tags: `agentx`, `muse`, `sglang`, `mi355x`, `layout:aggregated`, `aggregated`, `mix`, `concurrency`, `swa`, `prefill`, `scheduler`.

## Propose reason

C56 with the reference cache was slower than C40. A matched screen with FOOWW and per-stage counters could tell whether cache pressure or generic scheduler overhead prevented scaling.

## How to run

Run `./items/command` from this content directory using Python with `jsonschema`. It validates the record and recomputes the CPU-side evidence. For a GPU reproduction, use the recorded environment and run controls below. Pin the image and harness before allocating a node. The original site launcher is an archival dependency.

First pair cache on/off at fixed C with behavior-neutral match statistics. Then re-sweep on the enabled baseline. Compare admission policies at the same point and inspect cold first turns, TTFT, ISL, prefill queue and score.

## Result

The C56 screen with FOOWW gained about 50.6%, but measures a short screen. The official C56 FOOWW base averaged 56.09k. With the static EP4 test stack, C58 reached 57.57k. C60 SPF lost throughput as scored mean context fell and long early turns waited. FCFS, HRRN, LPM and dfs-weight did not improve the useful throughput envelope.

The table uses AgentX total tok/s/GPU. The selected rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `c40-to-c56-no-fooww` | 47,995.10 (1) | 45,528.00 (1) | -5.14% | operating-point | No FOOWW at either point. |
| `fooww-c56-screen` | 34,316.60 (1) | 51,685.60 (1) | +50.61% | directional | Same-node 900 s match-stats pair, two warmups per lane. |
| `c56-to-c58-with-perm` | 56,669.80 (1) | 57,571.80 (2) | +1.59% | operating-point | Same node; C56 one run, C58 two runs. |
| `c60-spf-knee` | 56,200.10 (1) | 42,541.80 (1) | -24.30% | operating-point | Same node, FOOWW on, SPF and no perm. |

## Environment

See [recorded environment](items/env/environment.md) for image, workload and topology. Run regimes distinguish screen and official measurement, including legacy two-warmup data where relevant.

## Watch out

The evidence combines a same-node short FOOWW screen with official operating-point comparisons on different nodes. It does not produce a clean factorial interaction effect. C60 starvation is an inference on queue and request evidence.

## Feed back

Keep FOOWW and the C58 throughput point. Carry a fixed-concurrency comparison for latency-sensitive use. Reassess prefill and request age when moving the concurrency knee.

## Sources

Archived queue entries specify two warmups per lane for both C56 screens.

The archive IDs below describe original evidence whose site paths are withheld. The retained run values, source locators and original file SHA-256 records are in `items/result/summary.json`. The included data records and matched-comparison replay work offline.

- `historical-archive/progress_points.csv-fdf732a463da`
- `historical-archive/working_process.md-ff3c08fa4933`
- `historical-archive/reproduce.md-3d55d0932a8c`
- `historical-archive/environment.md-5547ae11304f`

- `historical-archive/q_hc1.txt-a6525c68eb8b`
