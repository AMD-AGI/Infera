# Muse high-concurrency prefill chunk cliff and stall-free collapse

## Purpose

Capture the discriminating pipeline-off test and the second low-throughput signature.

## Tree position

- Parent: `case-muse-agentx-colocated`.
- Children: None.
- Edges: `related:muse-tp4-c58-operating-point`, `related:bottleneck-localization`, `related:pp-comm-overlap`.
- Tags: `agentx`, `muse`, `sglang`, `mi355x`, `layout:aggregated`, `aggregated`, `mix`, `prefill`, `ulysses`, `all-to-all`, `scheduler-stall`, `profiling`.

## Propose reason

At high concurrency, calibrated EXTEND samples priced compute and collectives but could not explain an hour-scale loss above chunk 16,384. Separate prolonged scheduler gaps from a genuine increase in steady-step compute.

## How to run

Run `./items/command` from this content directory using Python with `jsonschema`. It validates the record and recomputes the CPU-side evidence. For a GPU reproduction, use the recorded environment and run controls below. Pin the image and harness before allocating a node. The original site launcher is an archival dependency.

On the same node and at chunk 18,432 toggle only the Ulysses pipeline. Measure TP0 batch gaps, full-step timings, request-level ISL and cache hit mix. Compare another baseline-chunk run with pipeline disabled.

## Result

Pipeline-on chunk 18,432 scored 31.5k with 188 ≥5 s gaps, or 20.6k in the instrumented run. Pipeline-off scored 57.35k with zero scored gaps. C58 still had a 47.8k pipeline-off run with low ISL and no ≥5 s gap. The stable score near the baseline after disabling the pipeline suggests robustness, with no measured larger-chunk uplift above the base.

The table uses AgentX total tok/s/GPU. The selected rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `pipeline-off-18k` | 31,457.88 (1) | 57,346.01 (1) | +82.29% | matched | Same node and chunk, pipeline switch, one scored run per arm. |
| `wrong-cause-check` | 57,807.79 (1) | 47,793.43 (1) | -17.32% | directional | Stall-free low-ISL result at base chunk. This comparison does not isolate the collapse trigger. |

## Environment

See [recorded environment](items/env/environment.md) for image, workload and topology. Run regimes distinguish screen and official measurement, including legacy two-warmup data where relevant.

## Watch out

The 18k pipeline comparison has one clean control per arm. The py-spy run can contain observer overhead. The calibrated chunk-window attribution was provisional due to unattributed time.

## Feed back

Leave the launch policy pending a replicated 16k A/B. Keep the pipeline-gap and stall-free request-mix hypotheses distinct. Inspect admission age and long-first-turn service before proposing an SPF correction.

## Sources

The archive IDs below describe original evidence whose site paths are withheld. The retained run values, source locators and original file SHA-256 records are in `items/result/summary.json`. The included data records and matched-comparison replay work offline.

- `historical-archive/inferencex_result.json-a5598a0aa6a3`
- `historical-archive/inferencex_result.json-2e47e7fc4393`
- `historical-archive/inferencex_result.json-58d9b275d392`
- `historical-archive/inferencex_result.json-47147864eb43`
- `historical-archive/inferencex_result.json-b64399c5df73`
- `historical-archive/inferencex_result.json-69a029558c0b`
- `historical-archive/working_process.md-ff3c08fa4933`
- `historical-archive/reproduce.md-3d55d0932a8c`
- `historical-archive/environment.md-5547ae11304f`
