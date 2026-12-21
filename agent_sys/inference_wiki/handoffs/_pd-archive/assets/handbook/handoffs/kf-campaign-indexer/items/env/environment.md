# Environment (placeholder form)

## Campaign (2026-10-20 02:45Z .. 2026-10-21 11:31Z, several sessions; stopped when the node lend ended)

| item | value |
|---|---|
| GPU | 1 x AMD Instinct MI355X (gfx950, 256 CUs, 256 MB MALL) on <tuning-node>, `HIP_VISIBLE_DEVICES=2`; sparse-MLA and MoE campaigns ran on GPUs 0 and 1 of the same node |
| container image | `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261011` (public upstream image): sglang 11bfd868, aiter e7d2453, triton 3.7.0, torch 2.9.1+rocm7.2 |
| measurement image of the workset | ${IMAGE} (SGLang v0.5.21-based ROCm image); campaign image commits are descendants of it (checked with `git merge-base --is-ancestor`) |
| KernelForge | f107746, `pip install` into the image's venv; `kernel-agents forge-loop`, `--fellow triton-fellow`, `--gpu-target gfx950 --gpu-type mi355x` |
| agent model | `--model claude-opus-5-5` passed explicitly from 2026-10-21 05:29Z (session 6: iterations 13-16); earlier sessions (iterations 2-10) ran on KF's default model name, `claude-opus-5`, served by the gateway as opus-5 (tag `pre-opus55` in the campaign record) |
| task dir | ${WORK}/tasks/indexer (kernel file, driver.py, graph_harness.py, program.md, data/, campaign.env) |
| campaign dir | ${WORK}/campaigns/indexer (its own git repo, branch `forge-optimize`, + `forge_experiments/`) on shared storage so any node can `--resume` |
| node-local | `SGLANG_JIT_CACHE_DIR` (shared storage refuses rename), container, image |
| sglang deployment assumptions | `SGLANG_USE_AITER=1`, `--dsa-topk-backend sgl-kernel`, `SGLANG_DSA_FUSE_TOPK` true, `SGLANG_OPT_USE_TOPK_V2=false`, EAGLE 6 draft tokens, page 64, context 1,048,576 (+75 extra for the req_to_token width) |

## Kernel A/B in the serving image and e2e (2026-10-23)

| item | value |
|---|---|
| image | ${IMAGE} (SGLang v0.5.22-based ROCm image + local DCP patches): aiter 2bb549102, flydsl 0.3.4 series, torch 2.9.1+rocm7.2.0, triton 3.7.0; server-info 0.5.22.dev20261020+geae134d61f |
| model | ${MODEL_DIR} = GLM-5.2-MXFP4 (read-only) |
| topology | same-node PD: prefill GPU 0-3 (TP4 DPA), decode GPU 4-7 (TP4 DPA4, EAGLE 5/1/6), on <node-A> and <node-B> (crossed) |
| bench | AgentX (InferenceX 918524ff, aiperf), C56, 3600 s, 10 warm-up requests per lane, `SGLANG_SIMULATE_ACC_LEN=3.61` |
| overlay | ${KIT_DIR}/overlay mounted on the decode leg only, `PYTHONPATH=<overlay>`, `INFERA_KERNEL_{SPARSE,INDEXER,MOE}=1` |

## Upstream comparison (2026-10-29)
v0.5.22 public image (`lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018`) with aiter main 6fe1bfc's
`pa_mqa_logits.py` copied in; KF indexer driver inputs (rows 48-84, graph-wide tables).

## Access needed (no values)
GPU node lend (machine pool), LLM gateway credentials for KF read at runtime from the agent CLI settings (nothing
secret on disk), container runtime on the node.
