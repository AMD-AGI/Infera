# Muse TP8 capacity knee and parallel layout alternatives

## Purpose

Bound the first operating point on 1020 and record the evidence that constrained PP, DCP and high concurrency.

## Tree position

- Parent: `case-muse-agentx-colocated`.
- Children: None.
- Edges: `related:concurrency-sweep`, `related:measurement-discipline`, `related:deployment-shape`, `related:muse-fooww-prefix-reuse`.
- Tags: `agentx`, `muse`, `sglang`, `mi355x`, `layout:aggregated`, `aggregated`, `mix`, `concurrency`, `kv-capacity`, `pipeline-parallelism`, `dcp`.

## Propose reason

Client lanes left idle time, while brief high-C screens filled full KV. The series tested whether a larger full-KV pool or a different layout could sustain a larger active batch.

## How to run

Run `./items/command` from this content directory using Python with `jsonschema`. It validates the record and recomputes the CPU-side evidence. For the historical GPU procedure, use `historical-archive/source-path` and the run IDs cited in the summary. Pin the image and harness before allocating a node.

Run the compact-A4 screen at C96 and C128, then freeze an official C96 control before layout changes. For DCP compute per-rank KV heads and test both the real-acceptance probe and traffic path. For PP bracket per-stage KV and verify overlap/communication.

## Result

A21/A24 reached 36.76k at C96. The first C112 point was flat to negative. Same-node PP2×TP4 reached 93.9% of the TP8+hicoal 600 s comparison after per-stage sizing and transfer work. The DCP2+HiCache screen was about 20% below DCP1. TP8 already placed two KV heads on each rank.

The table uses AgentX total tok/s/GPU. The selected rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `coarse-official-anchor` | 32,983.48 (1) | 36,764.58 (2) | +11.46% | operating-point | Configuration bundle and C64 to C96 change together. |
| `initial-c112` | 36,764.58 (2) | 36,209.75 (1) | -1.51% | operating-point | Same recipe; host KV saturated at C112. |
| `short-capacity-package` | 23,018.29 (1) | 9,422.68 (1) | -59.06% | directional | Memory ratio and host sizing change together on a short screen. |
| `compact-c128-cliff` | 28,255.12 (1) | 12,079.32 (1) | -57.25% | directional | 600 s screens on compact A4. Check reset differences before causal attribution. |

## Environment

See [recorded environment](items/env/environment.md) for image, workload and topology. Run regimes distinguish screen and official measurement, including legacy two-warmup data where relevant.

## Watch out

Large short-screen variance and bundled controls limit causal attribution. PP, DCP, two independent TP4 replicas and a single later TP4 replica have different denominators and work placement.

## Feed back

The local anchor was C96. Preserve the PP and DCP bring-up as engineering evidence. Reopen high C after a cache-lifetime or image change, and test DCP in a layout where KV heads would actually replicate.

## Sources

The original files below are relative to the experiment worktree. Each source locator and the source file SHA-256 are recorded in `items/result/summary.json`.

- `historical-archive/source-path`
- `historical-archive/source-path`
- `historical-archive/source-path`
- `historical-archive/source-path`
- `historical-archive/source-path`
- `historical-archive/source-path`
