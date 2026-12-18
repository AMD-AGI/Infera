# Muse TP8 VERIFY and EXTEND kernel composition across baselines

## Purpose

Explain why individual kernel wins did or did not survive the serving loop and image migration.

## Tree position

- Parent: `case-muse-agentx-colocated`.
- Children: None.
- Edges: `related:kernels`, `depends-on:muse-tp8-sdma-baseline`, `related:muse-tp4-decode-step-anatomy`.
- Tags: `agentx`, `muse`, `sglang`, `mi355x`, `layout:aggregated`, `aggregated`, `mix`, `kernel`, `verify`, `extend`, `gemm`, `jit`.

## Propose reason

The live V2 batches had skewed lengths. Shortening VERIFY or EXTEND could help, but trace slices also left open whether upstream demand and cache work would change.

## How to run

Run `./items/command` from this content directory using Python with `jsonschema`. It validates the record and recomputes the CPU-side evidence. For the historical GPU procedure, use `historical-archive/source-path` and the run IDs cited in the summary. Pin the image and harness before allocating a node.

Use live length distributions for a V2 work-list test. Inspect dispatches/JIT traces for EXTEND, remove in-window specialization, then compare splits on the now-correct C112 stack. Validate JRP engagement in captured VERIFY and interleave both arms.

## Result

V2 r1 cleared +2.7% at C96. SP-VERIFY saved 75.6 s VERIFY while EXTEND grew 70.9 s in its test. EXTEND r1 regressed while compiling new specializations. r3 at MAX_SPLIT=1 and JRP later cleared modest same-node gains on the corrected C112 setup. Ported JRP on 1106 was −1.8% in the historical official pairs.

The table uses AgentX total tok/s/GPU. The selected rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `length-aware-verify` | 36,764.58 (2) | 37,772.31 (1) | +2.74% | matched | V2 work-list r1 vs two A21 controls, early official C96. |
| `extend-single-split` | 43,427.10 (3) | 44,482.55 (2) | +2.43% | matched | r3 MAX_SPLIT=1 on the restored C112 base. |
| `jrp-late-stack` | 44,387.68 (5) | 45,198.20 (2) | +1.83% | matched | JRP r1c on the C112 EXTEND r3 stack; final K2/K3 verdict. |

## Environment

See [recorded environment](items/env/environment.md) for image, workload and topology. Run regimes distinguish screen and official measurement, including legacy two-warmup data where relevant.

## Watch out

The V2 official C96 and late C112 two-warmup comparisons are distinct. The first r1 regression also had confounding stalls. The 1106 result uses a different image.

## Feed back

Reuse shape capture, real A/B and dispatch/JIT verification. Re-price each overlay after changes to cache, concurrency or image. Treat the SP-VERIFY work substitution as observed accounting and test causality with request joins.

## Sources

The original files below are relative to the experiment worktree. Each source locator and the source file SHA-256 are recorded in `items/result/summary.json`.

- `historical-archive/source-path`
- `historical-archive/source-path`
- `historical-archive/source-path`
- `historical-archive/source-path`
- `historical-archive/source-path`
- `historical-archive/source-path`
