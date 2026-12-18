# Muse TP8 runtime baseline recovery with SDMA

## Purpose

Record a runtime-default recovery and its impact on the experiment baseline.

## Tree position

- Parent: `case-muse-agentx-colocated`.
- Children: None.
- Edges: `related:measurement-discipline`, `enables:muse-tp8-kernel-composition`.
- Tags: `agentx`, `muse`, `sglang`, `mi355x`, `layout:aggregated`, `aggregated`, `mix`, `sdma`, `runtime`, `baseline-recovery`.

## Propose reason

A profile showed VERIFY time modes near 49 and 103 ms. The effective config diff found that the newer run chain inherited SDMA=0. Interleave on/off arms to distinguish a runtime setting from host or thermal variance.

## How to run

Run `./items/command` from this content directory using Python with `jsonschema`. It validates the record and recomputes the CPU-side evidence. For the historical GPU procedure, use `historical-archive/source-path` and the run IDs cited in the summary. Pin the image and harness before allocating a node.

Inspect the effective in-container HSA environment. On the archived C96 FOOWW configuration, alternate SDMA=1 and SDMA=0 with the same node and warmup/score protocol.

## Result

Restoring SDMA gave a 27.48% increase in the main interleaved comparison and about 25% on a second node.

The table uses AgentX total tok/s/GPU. The selected rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `sdma-interleaved` | 33,278.60 (2) | 42,424.20 (2) | +27.48% | matched | C96, two warmups per lane, interleaved on one node. |
| `sdma-second-node` | 34,430.60 (1) | 43,032.10 (1) | +24.98% | matched | C96 single pair on a second node. |

## Environment

See [recorded environment](items/env/environment.md) for image, workload and topology. Run regimes distinguish screen and official measurement, including legacy two-warmup data where relevant.

## Watch out

The scored hour used two warmups per lane. The comparison quantifies recovery from SDMA=0, with no isolated gain relative to the original official stack.

## Feed back

Carry the restored runtime into C112 and the kernel re-test. Keep the effect in a recovery ledger. A fresh baseline should record effective device runtime settings before allocating campaign time.

## Sources

The original files below are relative to the experiment worktree. Each source locator and the source file SHA-256 are recorded in `items/result/summary.json`.

- `historical-archive/source-path`
- `historical-archive/source-path`
- `historical-archive/source-path`
- `historical-archive/source-path`
