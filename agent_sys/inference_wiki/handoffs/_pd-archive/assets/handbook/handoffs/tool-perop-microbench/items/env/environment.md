# Environment (as recorded by the teammate; we did not run the tool)

| item | value |
|---|---|
| hardware | 8x AMD MI355X (288 GB HBM each, 256 MB MALL last-level cache) per node, single node |
| 2026-09-03 GLM-5.2 reports | sglang `0.5.18.dev20260825+g0c7ff19e3b a1f9508dd4+dirty`, aiter `757caae5+dirty`, torch `2.11.0+rocm7.2`, ROCm `7.2.26015`, triton `3.7.0`, flydsl `0.2.4` |
| AKLR main CI (2026-10-30) | upstream SGLang ROCm image v0.5.22 for MI35x with its bundled ROCm Triton 3.8.0 (the PyPI Triton wheel crashes when imported after PyTorch) |
| DeepSeek-V4 port | upstream SGLang ROCm image v0.5.19 (`rocm724`); `AITER_BF16_FP8_MOE_BOUND=16` |
| Kimi-K3 port | the model cookbook's MI355X recipe image (SGLang v0.5.19, `rocm720`); `SGLANG_USE_AITER=1 SGLANG_AITER_K3_OPT=1 AITER_FLYDSL_FORCE=1 AITER_SITUV2_A8W4=1 SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1` |
| AKLR kernels vs aiter comparison (2026-09-29) | SGLang v0.5.19 image, MI355X |
| model (GLM-5.2) | `GlmMoeDsaForCausalLM` MXFP4 (routed + shared experts of layers 3-77 MXFP4, rest BF16), fp8_e4m3 KV; `${MODEL_DIR}` |
| python path | `PYTHONPATH=/sgl-workspace/aiter:/sgl-workspace/sglang/python` inside `${IMAGE}` |
| launch | no torchrun: one `multiprocessing.Process` per TP rank, SGLang `PortArgs.init_new` |

Our stack (v0.5.22 overlay with DCP / index_share / idlefix patches) was never run through this tool.
