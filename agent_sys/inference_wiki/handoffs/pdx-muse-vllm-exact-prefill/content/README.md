# Muse vLLM batch cap and exact AITER host-metadata fix

## Purpose

Record exact prefill changes that improved the vLLM C58 baseline before replay experiments.

## Tree position

- Parent: `case-muse-agentx-vllm`.
- Children: None.
- Edges: `related:prefill`, `feeds:muse-vllm-swa-replay`, `feeds:muse-vllm-host-tier-stalls`.
- Tags: `agentx`, `muse`, `vllm`, `mi355x`, `layout:aggregated`, `aggregated`, `mix`, `prefill`, `chunking`, `metadata`, `aiter`.

## Propose reason

The r7 gap included prefill cost per token. A 32k batch-cap attempt had regressed. Trace and source reads then found blocking seq_lens transfer and metadata for chunks in all-SWA attention builders.

## How to run

Run `./items/command` from this content directory using Python with `jsonschema`. It validates the record and recomputes the CPU-side evidence. For a GPU reproduction, use the recorded environment and run controls below. Pin the image and harness before allocating a node. The original site launcher is an archival dependency.

Sweep the batch cap on identical host-KV settings. Isolate the exthost overlay on the confirmed 8192 cap, verify the effective builder and run patch-level equivalence checks.

Archived input: [`exthost.diff`](items/code/exthost.diff). The summary records the original SHA-256. The public copy uses standard repository-relative headers and a neutral opt-in variable.

## Result

r24 averaged 47.47k at the 8192 cap. The r28 candidate reached 51.52k (+8.53%) against two same-node r24 controls. The exact host-side change also improved C40 screens on the same node.

The table uses AgentX total tok/s/GPU. The selected rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `r24-batch-cap` | 45,637.38 (4) | 47,469.35 (2) | +4.01% | directional | Four-node r7 family includes diagnostic or neutral variants. |
| `r28-metadata` | 47,469.35 (2) | 51,516.70 (1) | +8.53% | matched | C58 on the same node and GPU half; one candidate, two controls. |
| `c40-screen-metadata` | 40,804.20 (1) | 42,484.05 (2) | +4.12% | directional | Short screens and different GPU halves on one node. |

## Environment

See [recorded environment](items/env/environment.md) for image, workload and topology. Run regimes distinguish screen and official measurement, including legacy two-warmup data where relevant.

## Watch out

One r28 full-duration candidate anchors the immediate delta. The batch-cap step uses a cross-node background. Bit-exactness evidence is scoped to the patch tests.

## Feed back

Use r28 as the exact comparison for cache experiments. Upstream the swappable sub-change separately when the other part overlaps existing work. Re-evaluate the remaining gap after reducing metadata overhead.

## Sources

The archive IDs below describe original evidence whose site paths are withheld. The retained run values, source locators and original file SHA-256 records are in `items/result/summary.json`. The included data records and matched-comparison replay work offline.

- `historical-archive/results.csv-a84ea83232d5`
- `historical-archive/working_process.md-3d96507fb21a`
- `historical-archive/changes.md-dc994153a69d`
- `historical-archive/reproduce.md-73cca2b43821`
- `historical-archive/environment.md-c41d65ed0669`
