# Muse configuration-only InferenceX C58 sweep

## Purpose

Verify that the public image and recipe flags were sufficient for the high-throughput point.

## Tree position

- Parent: `case-muse-agentx-colocated`.
- Children: None.
- Edges: `related:muse-tp4-c58-operating-point`, `related:muse-ep4-expert-placement`, `related:measurement-discipline`.
- Tags: `agentx`, `muse`, `sglang`, `mi355x`, `layout:aggregated`, `aggregated`, `mix`, `inferencex`, `publication`, `concurrency`, `interactivity`.

## Propose reason

The best local C58 stack carried a small EP4 patch. The later placement experiments made it practical to test whether a smaller configuration-only diff retained the throughput result.

## How to run

Run `./items/command` from this content directory using Python with `jsonschema`. It validates the record and recomputes the CPU-side evidence. For a GPU replay, use a pinned workflow head and the corresponding
recipe below. Set up the AgentX runner and model access on an approved allocation. The original site launcher is absent
from this handoff. Use the public workflow and source recipes to identify overrides and effective serving flags.

Run the public image TP4/EP4 recipe with FOOWW enabled and scratch reclaim disabled at C58 under the benchmark's review workflow. Take the published C40 point from the same image. Read output throughput and interactivity from the benchmark artifact.

Archived input: [`agentic.yaml`](items/code/agentic.yaml). Its source and SHA-256 are recorded in the summary.

The [published C40 recipe](items/code/agentic-c40.yaml) and submitted C58 recipe have the same shared serving configuration. Their selected overrides differ by concurrency, FOOWW and scratch reclaim. The C40 run started November 10 UTC and the C58 run started November 24 UTC. [C40 workflow](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/42879019953) · [C58 workflow](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45324251770)

## Result

The C58 sweep reached 57,685.76 tok/s/GPU. Output throughput rose from 335.99 to 426.25 tok/s/GPU. P90 normalized E2E interactivity fell from 37.04 to 23.44 and P90 TTFT rose from 2.41 to 5.28 s. One dropped error was recorded in each artifact.

The table uses AgentX total tok/s/GPU. The selected rows and source locators are in `items/result/summary.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `published-c40-to-submission-c58` | 48,417.84 (1) | 57,685.76 (1) | +19.14% | operating-point | Different sweep runs; same public image and TP4/EP4 trace. |

## Environment

See [recorded environment](items/env/environment.md) for image, workload and topology. Run regimes distinguish screen and official measurement, including legacy two-warmup data where relevant.

## Watch out

This is a cross-sweep operating-point comparison. The public C40 baseline of 48,417.84 is distinct from the project target anchor of 47,866. The sweep artifact supplies no model-quality verdict.

## Feed back

Publish the throughput/interactivity pair with the configuration rather than attributing the change to a single kernel. Keep the local fixed-C40 A/B as the causal FOOWW comparison.

## Sources

The table's source locators and archived file SHA-256 values appear in `items/result/summary.json`.
Public action links identify workflows and may require GitHub authentication for downloads. The two archived
`results_bmk/agg_bmk.json` snapshots are included as [C40](items/result/c40-agg_bmk.json) and
[C58](items/result/c58-agg_bmk.json). Their bytes match the source hashes in the record. Artifact retention is
controlled by the upstream workflow.
Identifiers under `historical-archive/` describe omitted site materials whose source digests are retained.

- `https://github.com/SemiAnalysisAI/InferenceX/actions/runs/42879019953`
- `https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45324251770`
- `historical-archive/evidence-rows`
- `https://github.com/SemiAnalysisAI/InferenceX/pull/5193`
- `historical-archive/deployment-procedure`
- `historical-archive/environment`
