# main — kf_kernel_optimization

Kernel optimization starts through the primary `agent-sys-kernel-forge` skill.
This parent task [composes that skill](../forge-migration.md) with serving
acceptance; embedded campaign records are historical.

Compose the kernel skill for one operator, then integrate the reviewed candidate
into the serving engine (overlay) and validate it end to end.

This task runs nothing itself; its work is its subgraph.

| task | agent | inputs | outputs | goal |
|---|---|---|---|---|
| `kf_kernel_optimization` | ai | — | kernel_campaign_result | Optimize an operator with KernelForge, integrate it into the engine and validate end to end. |

## Overview

One AI leaf supplies the skill with a target justified by live time share and a
production contract: pristine == production, calibrated oracle/gates, served
shapes and execution mode. The skill owns shared setup, preparation, execution,
inspection/recovery and review. The leaf consumes its reviewed candidate and
evidence, then owns re-measurement in the serving image, a gated overlay,
engagement proof per served shape, a one-variable e2e A/B and an honest verdict
(`kept`, `rejected`, `neutral`, `void` or `open`). Its brief is
`assets/kf_kernel_optimization.task/readme.md`.

Required: read/use the primary
[`agent-sys-kernel-forge` skill](https://github.com/AMD-AGI/Infera/blob/main/agent_sys/tools/skill/agent-sys-kernel-forge/SKILL.md),
locally at `$INFERA_REPO/agent_sys/tools/skill/agent-sys-kernel-forge/SKILL.md`
when it is not installed. Retain its result, source identities, external AKLR KB
delivery/use evidence and unchecked gates with the serving verdict. Read
[skill discovery and parent responsibilities](../forge-migration.md).

Variables: `--var infera_repo=... --var hyperloom_repo=... --var aklr_repo=...` select
the maintained workflow and selected external sources; `--var forge_python=...` selects
the campaign interpreter. `--var forge_source_session=...` forwards an existing
source-selection record as `FORGE_SESSION_JSON`, including when invoking the Infera
e2e adapter, so its source choice and fallback are reused. Default
`--var forge_input_mode=workset` uses `MODEL_DIR`
(checkpoint) and `IMAGE` (serving image), set with `--var model_dir=... --var image=...`.
Native `--var forge_input_mode=aklr` instead accepts `--var aklr_schema=...` or
`--var aklr_schema_file=...`; without a serving context, its serving/e2e verdict is
`open` even when the kernel passes native validation. No input handoff is declared: the leaf takes its operator from an
`operator_workset` or a `kernel_profile` of the same model when one exists, and otherwise profiles one live-shape step
first or reports that no target can be chosen.

Check: `check_kernel_campaign_result` (summary `status`, no template text, no secrets) plus agent_sys's own
`reproducible` rules (five README sections, the `env` item, an executable `items/command` or `items/script`). The check
is a minimum bar; polishing past it is wasted effort.

## Examples shipped with this package

Selected validated operator examples in `assets/examples/<id>/` (`README.md` + `items/`). Examples cover GLM-5.2-MXFP4 and DeepSeek-V4.1 Flash decode on MI355X (gfx950), SGLang. Preserve each result’s stated acceptance and qualification scope.

| example | operator / role | outcome |
|---|---|---|
| `kf-overlay-integration` | Import-hook overlay, dispatch guards, engagement and integration procedure | Independently validated operator scope; serving qualification separate |
| `kf-campaign-sparse-mla` | Triton sparse MLA, MTP verify rows | 3.165x KF, 3.13-3.48x in image; kept (bundle); upstream PR re-engineered |
| `kf-campaign-indexer` | DSA indexer logits + top-2048 | 3.153x KF, exact; kept (bundle), engaged only at rows 60-120 |
| `kf-campaign-moe-mxfp4` | MXFP4 MoE, EP1 | 1.105x; oracle fixed first; roofline bound <= ~1.10x over iter 8 (not consumed); kept (bundle) |
| `kf-campaign-fused-indexer` | fused small-row indexer | exact 1.36x op, -1.5 % e2e; neutral |
| `kf-campaign-dcp-sparse` | DCP split-K sparse MLA + LSE | 1.691x KF; e2e inside node spread; open |
| `dsv41-decode-kf-campaign` | DeepSeek-V4.1 Flash validated mHC, sparse MLA and indexer workset results | Independent operator timing and in-process bundle evidence |

## How this package links to the others

The kernel-level packages form one chain for a new model; each can run alone when its input already exists.

| package | produces | relation to this one |
|---|---|---|
| `decode_bench_tool_build` | `decode_bench_tool` (fake-input decode, per-op microbench, in-process step bench) | the tools used to profile and, without a deployment, to A/B a kernel at decode shapes |
| `kernel_profiling` | `kernel_profile`, `decode_bench_sweep` | op time share per phase and the served shape distribution: step 1 of this task needs them |
| `operator_workset_extraction` | `operator_workset` | definitions, shapes, blobs, references and weights: the KF task's cases and oracle come from here (`workset-glm52-decode`) |
| `kf_kernel_optimization` (this) | `kernel_campaign_result` | one operator optimized, integrated, judged end to end |
| `gemm_retune` | `gemm_tuned_configs` | the cheaper lever for GEMM-bound ops (untuned shapes from live logs, offline tuner, engagement check); try it before a KF campaign on a GEMM |

The [serving optimization workflow](../../../../workflows/serving-optimization/README.md) treats a kernel overlay as one decode-step lever among layout,
memory, transfer and router levers. See [kf-decode-overlay](../../../../handoffs/glm-5-2/kf-decode-overlay/README.md) for the historical overlay comparison.
Run this package when the decode leg is step-bound and a few operators dominate the step, then feed its verdict
back into the serving experiment ledger.

Resolve the Wiki links in this brief from the Infera checkout specified by `$INFERA_REPO` (`--var infera_repo=...`). Read each canonical handoff at `agent_sys/inference_wiki/handoffs/<model>/<id>/README.md` in that checkout.

Hard limits shared with the other packages: delete nothing outside the task workspace; only GPUs checked idle and
containers the task started; no secret values, hosts, people or internal registries in a handoff; simulated
acceptance is speed only, never correctness.
