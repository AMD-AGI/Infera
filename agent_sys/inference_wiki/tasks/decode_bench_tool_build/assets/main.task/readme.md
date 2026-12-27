# main — decode_bench_tool_build

Current kernel campaign route: [Hyperloom Forge and public AKLR KB](../forge-migration.md).
Use `agent-sys-kernel-forge`; embedded campaign records are historical.

Build or adapt decode benchmarking/profiling tools for a NEW model: fake-input server decode, per-operator micro-bench
with op capture, in-process whole-step decode bench; prove each against the real server.

This task runs nothing itself; its work is its subgraph. Variables: `model_dir` (-> `$MODEL_DIR`), `image`
(-> `$IMAGE`). Pass them with `--var model_dir=... --var image=...` (both are required; the package does not load
without them).

| task | agent | inputs | outputs | goal |
|---|---|---|---|---|
| `build_tool` | ai | — | decode_bench_tool | Build decode bench/profiling tools for a new model and prove them against the real server. |

The leaf brief is `assets/build_tool.task/readme.md`.

## Examples shipped with this package

Under `$AGENT_SYS_TASK_PACKAGE/assets/examples/<id>/` (README.md + `items/`), from the GLM-5.2 and DeepSeek-V4.1 Flash work; retained as public Wiki handoff examples:

| id | what it is |
|---|---|
| `decode-bench-tools-overview` | parent: which tool family answers which question, side-by-side comparison, cross-tool calibration evidence, choosing for a new model |
| `tool-fake-input-decode` | tool 1: fake-input decode through the real SGLang server (fake KV transfer backend + `--fake-prefill` client), its fake-only patches, experiments and traps |
| `tool-perop-microbench` | tool 2: a teammate's per-operator micro-bench with module pre-hook op capture and shape export (second-hand, code-read only), with a new-model porting checklist |
| `tool-inprocess-step-bench` | tool 3: our in-process whole-step speculative decode bench (complete code, tests, build history, server-equivalence evidence, porting table) |
| `dsv41-decode-bench-tool-nightly` | DeepSeek-V4.1 Flash Tool 2 and Tool 3 ports for the full speculative decode step in the pinned nightly image |
| `dsv41-fake-input-decode` | DeepSeek-V4.1 Flash fake-input native decode |
| `dsv41-inproc-tools-vllm` | DeepSeek-V4.1 Flash vLLM speculative in-process benchmark |

## How this package links to the others

Five independent packages cover the kernel-level work on a new model; none consumes another's handoff as a formal
input, each one's brief tells the agent which sibling handoffs to read.

| package | output kind | relation to this one |
|---|---|---|
| `decode_bench_tool_build` (this) | `decode_bench_tool` | the tool and its calibration against the server |
| `kernel_profiling` | `kernel_profile`, `decode_bench_sweep` | profiles decode with the tool built here (and the live server), runs ISL / batch sweeps |
| `operator_workset_extraction` | `operator_workset` | turns a kernel profile into per-operator shape distributions, references and tolerances |
| `kf_kernel_optimization` | `kernel_campaign_result` | optimizes one operator with KernelForge from its workset and brings it back into the engine, validated end to end |
| `gemm_retune` | `gemm_tuned_configs` | harvests untuned GEMM shapes from live logs, tunes them offline, verifies engagement, A/B end to end |

The [serving optimization workflow](../../../../workflows/serving-optimization/README.md) covers PD bring-up, baseline and repeated optimization.
Use the [model intake handoff](../../../../handoffs/glm-5-2/model-intake/README.md) as the starting point of step 1 here. Keep a lever found with these tools only after an A/B on the live PD stack.

Resolve the Wiki links in this brief from the Infera checkout specified by `$INFERA_REPO` (`--var infera_repo=...`). Read each canonical handoff at `agent_sys/inference_wiki/handoffs/<model>/<id>/README.md` in that checkout.
