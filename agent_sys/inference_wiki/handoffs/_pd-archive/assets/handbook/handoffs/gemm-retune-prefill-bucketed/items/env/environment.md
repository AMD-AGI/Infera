# Environment (placeholder form)

Nothing in this handoff was tuned or run end to end; the environment below is that of the run whose prefill log was
harvested (llr45) and of the teammate's exact-M prefill tune (second-hand).

## Hardware
| Item | Value |
|---|---|
| Nodes | `<prefill-node>` -> `<decode-node>` (cross-node 4+4 PD, KV over Mooncake RDMA, 8 rails) |
| GPUs | 8 x AMD Instinct MI355X per node (gfx950, cu_num 256 = the values in every tuned-csv key); 4 used per leg |
| Tuning GPUs (decode retune that ran; planned for this one) | 4 free MI355X on `<tuning-node>`, same image; teammate prefill tune: 3 GPUs of another node [second-hand] |

## Software
| Item | Value |
|---|---|
| Image | `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches (same image for tuning and serving) |
| aiter in the image | commit not recorded (other v0.5.22 images in this campaign carry 2bb549102; e7d2453 is the v0.5.21 image's aiter); read it with `git -C /sgl-workspace/aiter rev-parse HEAD`; NOT diffed against the checkout below |
| aiter used for the code read | upstream ROCm/aiter checkout at 5ce8f6218 (2026-07-21): `aiter/tuned_gemm.py`, `aiter/jit/core.py`, `csrc/py_itfs_cu/gemm_common.cu`, `csrc/gemm_a16w16/gemm_a16w16_tune.py`, `csrc/gemm_a16w16/README.md` |
| Tuner | `csrc/gemm_a16w16/gemm_a16w16_tune.py --libtype all --with-hipblaslt --mp <n>` (backends asm, flydsl, skinny, torch, triton, opus + hipBLASLt) |
| Model | `${MODEL_DIR}` = GLM-5.2-MXFP4 |
| Scripts | `items/code/*.py` run with any Python 3 (stdlib only), outside the container |

## Serving configuration of the harvested run (llr45)
| Leg | Configuration |
|---|---|
| Prefill | 1 worker, PP4 x TP1 on 4 GPUs, chunk 8192, `--pp-async-batch-depth 1`, EAGLE 3/1/4, `index_share_for_mtp_iteration` on, PP comm overlap OFF; no tuned-csv mount (the harness mount hook was decode-only) |
| Decode | TP4 / DP4 DP-attention, EAGLE 3/1/4, simulated acceptance 2.99, mem fraction 0.95, decode custom all-reduce OFF, decode tuned csvs #1 and #2 mounted |
| Load | AgentX closed loop, C104, 3600 s |
| Env affecting the lookup | `AITER_CONFIG_GEMM_BF16` unset (model_configs scan on); optional `AITER_LOG_TUNED_CONFIG=1` for per-hit logging |
