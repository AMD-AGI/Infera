# Environment (placeholder form)

## When
2026-09-15, about 06:00-10:00 UTC, one scheduler-held node (<node-A>).

## Hardware
- 8 x AMD Instinct MI355X (gfx950, device 0x75a3), NPS1 / SPX, 1400 W cap, 288 GB HBM per device.
- Pre-launch snapshot: all 8 GPUs idle (0 % util, 36-42 C, about 230 W, no KFD PIDs).
- Host ROCm 7.0.1; container ROCm 7.2.0 (the node-control point p0 covers the mismatch).
- Shared node: other tenants' containers were present; one container outside the scheduler took the
  GPUs at one point and killed a profile attempt.

## Software
| component | value |
|---|---|
| base image | upstream SGLang v0.5.18, ROCm 7.2.0, MI35x |
| `${IMAGE}` round 1 | base + team GLM-5.2 SGLang fork `56fae0a51` (branch `dev_glm52_0907`) + PR #51 + PR #50; fork head `51f33fafb` |
| `${IMAGE}` round 2 | base + fork + PR #51 + PR #54 (tree `ba0dec654`) + AITER fork `2c71811b32` + AITER PR #20 (`7b02134f0a`, Python-only) |
| old-pin image (p0) | the published-baseline image of the previous round |
| PR heads | #51 `d9af16ba97`, #50 `58caad9b69`, #54 `1557d11a07` |
| AITER base | `2c71811b32` (fork main tip at the time) |
| harness | in-process decode bench (`profile_decode.py` + opt-in profiling module), mounted into the container |

Container env seen in profile metadata (subset): `AITER_GPU_ARCHS=gfx950`, `AITER_USE_FLYDSL_MOE_SORTING=1`,
`HIP_FORCE_DEV_KERNARG=1`, `SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD=2048`, `SGLANG_MOE_PADDING=1`,
`SGLANG_OPT_USE_TOPK_V2=False`, `SGLANG_GLM_NEXTN_MOE_PTPC=0|1` (per arm; read at model load, so one
container per value).

## Model
`${MODEL_DIR}` = GLM-5.2-MXFP4 (408 GB, 282 shards): `model_type glm_moe_dsa`, 78 hidden layers, 64 attention
heads, 1 NextN layer, `index_topk 2048`, `quant_method quark` with empty `layer_quant_config` and MXFP4 global
scheme; 768 of 781 `model.layers.78.*` exclude entries are `.mlp.experts.*` (BF16 2-D tensors, no scales),
which is why PR #51 can inject per-channel FP8 for the draft MoE.

## Container host fixes that were needed (generic)
uid/gid passthrough for a root-squashed NFS result dir; a writable AITER tuning-config dir; explicit
`--user` for an LDAP-only uid; strip an unreadable dir from `PATH`.

## Secrets
None beyond ordinary read access to the source repositories.
