# main — gemm_retune

Current kernel campaign route: [Hyperloom Forge and public AKLR KB](../forge-migration.md).
Use `agent-sys-kernel-forge`; embedded campaign records are historical.

Retune GEMMs for a new model: harvest untuned shapes from live logs, tune offline (aiter tuner), merge/mount the configs, verify engagement, A/B end to end; decode exact-M vs prefill bucketed.

This task runs nothing itself; its work is its subgraph.

| task | agent | inputs | outputs | goal |
|---|---|---|---|---|
| `gemm_retune` | ai | — | gemm_tuned_configs | Retune untuned GEMM shapes for a new model and prove the gain end to end. |

## Overview

One AI leaf, `gemm_retune` (its readme is the whole brief): reference run at the target operating point -> harvest the
library's fallback lines -> analysis gate (time share from a step trace, upstream / image tables, tuner microbench) ->
build the tuner input (exact M for decode-like legs, padded-M buckets for prefill-like legs) -> tune offline in the
same image -> pre-mount check (name, duplicate keys, lookup simulation) -> mount read-only -> verify engagement in the
next log -> one-variable e2e A/B. Output: one `gemm_tuned_configs` handoff (content type `reproducible`); its check
is light (`items/result/summary.json` with `status`, no placeholders, no secrets).

Variables (the leaf's `env:` block): `MODEL_DIR` (checkpoint), `IMAGE` (serving image; tune and serve in the same one).
Pass them with `--var model_dir=... --var image=...`.

Examples, copied at build time to `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/` (`README.md` + `items/`; published
as `kbk-<id>`), both from GLM-5.2 on MI355X with SGLang + aiter:

| id | what it shows | status |
|---|---|---|
| `gemm-retune-decode` | exact-M decode retune that ran: csv #1 75 shapes +0.9 % (n=1, step p50 down on every rank), csv #2 49 FP8-draft shapes neutral; harvest and pre-mount check tools; code read of aiter merge / lookup / padding; traps | kept |
| `gemm-retune-prefill-bucketed` | prefill: 3,523 exact-M fallback shapes -> 38 padded-M bucket rows (22 after dedupe); a teammate's exact tune of 5 hot shapes found the default kernel family (< 0.3 %, second-hand) | open (planned, not run) |

## How this package links to the others

The five kernel packages are independent task packages; each can run alone, and their outputs feed each other by hand:

| package | gives / takes | link to GEMM retune |
|---|---|---|
| `decode_bench_tool_build` | builds decode bench / profiling tools for a new model | the in-process step bench (`handoff:tool-inprocess-step-bench`) gives a graph-mode kernel ranking of a decode step: the time share of each fallback GEMM |
| `kernel_profiling` | kernel / operator profiles on the bench and the live server, ISL / batch sweeps | where the engine logs and step traces for the harvest and the analysis gate come from (`handoff:profile-e2e-live-server`, `handoff:kernel-profiling-overview`) |
| `operator_workset_extraction` | per-op shape distributions at the live operating point | its GEMM rows name the (N,K) and M a retune targets (`handoff:workset-glm52-decode`) |
| `kf_kernel_optimization` | KernelForge kernels for hot non-GEMM ops, overlay integration, e2e | the next lever when the step is dominated by attention / MoE / indexer kernels rather than table-dispatched GEMMs |
| `gemm_retune` (this) | tuned GEMM tables, engagement evidence, e2e A/B | data-file lever, no engine change; ~1 % on GLM-5.2 |

GEMM retune is a step-time lever in the [serving optimization workflow](../../../../workflows/serving-optimization/README.md). The historical
[aiter-gemm-retune](../../../../handoffs/glm-5-2/aiter-gemm-retune/README.md) handoff measured +0.9 % under the recorded
[measurement-discipline](../../../../handoffs/glm-5-2/measurement-discipline/README.md). Run this package when a serving leg's step time binds and its log shows
fallback lines. Feed the kept CSV back into the serving optimization loop as one ledger row.

Resolve the Wiki links in this brief from the Infera source checkout used for export. Read each canonical handoff at `agent_sys/inference_wiki/handoffs/<model>/<id>/README.md` in that checkout.

Hard limits: delete nothing outside the task workspace; only containers you started and GPUs you checked idle; never
write into the image's own tables; no secret values, hosts, people, registries or image tags in a handoff. Guidance:
GLM-5.2 numbers are priors; analysis (code in the image, upstream search, a step trace) before costly runs; one
variable per A/B with the noise band stated; step back to the step's dominant kernels when a pass moves nothing.
