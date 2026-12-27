# main — operator_workset_extraction

Current kernel campaign route: [Hyperloom Forge and public AKLR KB](../forge-migration.md).
Use `agent-sys-kernel-forge`; embedded campaign records are historical.

Turn a kernel profile into an operator workset for kernel optimization: per-op shape distribution measured at the live operating point, reference implementation, tolerances, and harness.

This task runs nothing itself; its work is its subgraph.

| task | agent | inputs | outputs | goal |
|---|---|---|---|---|
| `operator_workset_extraction` | ai | — | operator_workset | Turn a kernel profile into an operator workset (shapes, reference impl, tolerances, harness). |

## Overview

One AI leaf follows the GLM-5.2 decode workset's 8-step recipe, extended to steps 0-10 (intake, pin the deployment,
iteration structure, live batch distribution -> kernel rows, kernel path per row range from code, measured support
points, attribution, ranking, generation, reference == production and gate calibration, handoff) and writes one `operator_workset` handoff
(content type `code`: README sections Purpose / Interface / Boundary + `items/codes/`). Its check
(`check_operator_workset`) is light on purpose: no template text, no secret values; correctness of shapes, shares and
references is the agent's responsibility, not the check's.

Variables (the leaf's `env:` block): `MODEL_DIR` (checkpoint), `IMAGE` (serving image). Pass them with
`--var model_dir=... --var image=...`. The kernel profile and the live decode log of the deployment to match come from
the requester; the leaf takes its own if none is given.

## Examples shipped with this package

At `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/` (`README.md` + `items/`), cited as `handoff:<id>`:

| id | what it shows |
|---|---|
| `workset-glm52-decode` | the GLM-5.2 decode workset: 8-step recipe, 13 definitions / 80 workloads, 75.1 % coverage, per-op shares over four batch support points, the generator / analyzer / live-batch helper / MoE oracle fix; and its two failures: an assumed batch model (~9 per rank vs live 4.6-5.4) and a MoE reference 13 dB off production |
| `dsv41-decode-worksets-kfcap` | Live DeepSeek-V4.1 Flash decode input capture, workset shapes and independent reference-gate staging |

## How this package links to the others

The five kernel packages form a chain; each runs on its own and reads the previous one's handoff when the requester
supplies it. Their examples are retained in the public Wiki.

| package | produces | relation to this one |
|---|---|---|
| `decode_bench_tool_build` | `decode_bench_tool` (fake-input decode, in-process step bench, per-op microbench) | the bench that measures the support points (step 5); the per-op microbench's export is an alternative shape source |
| `kernel_profiling` | `kernel_profile`, `decode_bench_sweep` | the profile and ISL / batch sweeps this task turns into a workset |
| `operator_workset_extraction` (this) | `operator_workset` | shapes, probabilities, shares, references, gates |
| `kf_kernel_optimization` | `kernel_campaign_result` | consumes the workset: one KernelForge task per ranked op, then e2e validation in the deployment |
| `gemm_retune` | `gemm_tuned_configs` | the route for GEMM rows of the ranking (untuned shapes harvested from live logs, offline tuning, engagement check) |

The [serving optimization workflow](../../../../workflows/serving-optimization/README.md) supplies the deployment this task matches (decode leg layout,
concurrency, live logs). Return non-kernel levers from the ranking (communication / custom all-reduce, layout, MTP
depth) to its experiment loop. A kernel win counts only after an e2e A/B in that deployment. See
[kf-decode-overlay](../../../../handoffs/glm-5-2/kf-decode-overlay/README.md) and [kf-campaign-fused-indexer](../../../../handoffs/glm-5-2/kf-campaign-fused-indexer/README.md) for historical evidence of a 1.36x op
speedup with -1.5 % end to end (single run).

Resolve the Wiki links in this brief from the Infera checkout specified by `$INFERA_REPO` (`--var infera_repo=...`). Read each canonical handoff at `agent_sys/inference_wiki/handoffs/<model>/<id>/README.md` in that checkout.

Hard limits shared by all packages: delete nothing outside the task workspace; only containers you started and GPUs
you checked idle; label assumed, profiled and simulated-acceptance numbers as such; no secret values, hosts, people or
internal registries in any handoff.
