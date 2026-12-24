# main — kernel_profiling

Current kernel campaign route: [Hyperloom Forge and public AKLR KB](../forge-migration.md).
Use `agent-sys-kernel-forge`; embedded campaign records are historical.

Profile decode (and prefill) of a model at the kernel/operator level with the decode bench tools and on the live PD server; attribute time to ops and shapes per phase; run ISL/batch sweeps.

This task runs nothing itself; its work is its subgraph.

| task | agent | inputs | outputs | goal |
|---|---|---|---|---|
| `kernel_profiling` | ai | — | kernel_profile, decode_bench_sweep | Profile a model at kernel/op level (bench tools + live server) and rank ops by share per phase. |

## Overview

One AI leaf (`kernel_profiling`, brief in `assets/kernel_profiling.task/readme.md`) produces two `reproducible`
handoffs: a `kernel_profile` (per-phase split, ranked ops with shapes, communication share, what could not be seen,
targets with ceilings) and a `decode_bench_sweep` (one layout / ISL-mix / batch question answered with a shuffled,
gated sweep). The only checks are light (`items/result/summary.json` with `status`, no secrets; agent_sys adds the five
README sections, the `result` / `env` items and an executable `items/command`). Variables: `MODEL_DIR` (checkpoint),
`IMAGE` (SGLang serving image); pass `--var model_dir=... --var image=...`.

## Examples (GLM-5.2, shipped at `assets/examples/<id>/`, retained as public Wiki Handoff examples)

| id | kind | what it shows |
|---|---|---|
| `kernel-profiling-overview` | kernel_profile | parent: where to profile (bench vs live), graph-ON time + eager-twin shapes, per-phase split, comm share, what each ROCm profiler sees; index of the others |
| `profile-ep8-c256-decode` | kernel_profile | in-process bench, TP8 / EP8 / DPA C256: profiler design, graph-visibility probe, top-10 and category shares |
| `profile-pr51-50-54-c256` | kernel_profile | judging three kernel PRs: backend engagement gate, reachable ceiling, ABBA deltas |
| `profile-decode-side-prefill-shapes` | kernel_profile | verify / draft-extend shapes on the PD decode leg: shape recorder, hot-ops join, graph-gate patch |
| `profile-e2e-live-server` | kernel_profile | live PD server toolbox (logs, `/metrics`, probes, py-spy, `/start_profile`) and the invisible verify graph |
| `sweep-tp4-ep4-dpa`, `sweep-tp4-noep-dpa`, `sweep-tp4-highconc-ep`, `sweep-tp8-ep8-vs-ep1` | decode_bench_sweep | layout sweeps (DP attention on/off, EP on/off, TP4 vs TP8) |
| `sweep-isl-300k-fraction-c64`, `sweep-isl-500k-fraction-c48`, `sweep-heterogeneous-isl-batch` | decode_bench_sweep | long-ISL share sweeps and the ragged-batch bench feature |

## How this package links to the others

The five kernel packages are independent (no declared inputs); hand a handoff from one to the next by giving its path
to the next task's requester.

| package | gives / takes |
|---|---|
| `decode_bench_tool_build` | builds the decode bench this package profiles with (`decode_bench_tool`; examples `tool-*`, `decode-bench-tools-overview`) |
| `kernel_profiling` (this) | ranked, shaped op table per phase at the live batch; layout / ISL sweeps |
| `operator_workset_extraction` | turns the profile into an operator workset over the batch distribution (`workset-glm52-decode`) |
| `kf_kernel_optimization` | optimizes workset operators with KernelForge and validates them end to end (`kf-campaign-*`, `kf-overlay-integration`) |
| `gemm_retune` | retunes the untuned GEMM shapes the profile and the live log expose (`gemm-retune-*`) |
| [serving optimization workflow](../../../../workflows/serving-optimization/README.md) | the serving experiment loop whose decode-step and kernel optimization levers these packages feed. See [decode-step-anatomy](../../../../handoffs/glm-5-2/decode-step-anatomy/README.md), [kernels](../../../../handoffs/glm-5-2/kernels/README.md) and [misc](../../../../handoffs/glm-5-2/misc/README.md) for historical handoffs. |

Resolve the Wiki links in this brief from the Infera checkout specified by `$INFERA_REPO` (`--var infera_repo=...`). Read each canonical handoff at `agent_sys/inference_wiki/handoffs/<model>/<id>/README.md` in that checkout.

Hard limits shared with the other packages: delete nothing outside the task workspace; only GPUs checked idle and
containers you started; profiled runs and simulated-acceptance runs are never quoted as throughput or correctness; no
secret values, hosts, people or internal registries in any handoff.
