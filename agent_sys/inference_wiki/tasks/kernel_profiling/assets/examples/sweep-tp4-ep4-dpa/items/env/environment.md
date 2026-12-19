# Environment (placeholder form) — TP4 / EP4 DPA sweep, 2026-09-10

## Hardware
- One node `<node-A>`, 4 of 8 AMD Instinct MI355X selected (GPUs 0,1,2,3), gfx950:sramecc+:xnack-.
- 294,896 MiB GPU memory reported per GPU; driver 6.14.14.
- Docker with containerd snapshotter; the probe of the real backing store showed ample space (27.9 TiB total).
- Not captured for this sweep: host CPU/RAM snapshot, RDMA/NIC details (single-node TP/EP, no network claim).
- Shared host: GPU exclusivity checked at setup and process exit, not continuously.

## Software
| Component | Version | How known |
|---|---|---|
| Image | `${IMAGE}`: ROCm SGLang image on upstream base `lmsysorg/sglang:v0.5.18-rocm720-mi35x` | image id checked by the launcher before every point |
| SGLang | fork commit `402df1e1e453e1e85ec0f5ac4052d36598cc691a` (GLM-5.2 development fork) | `git -C /sglang rev-parse HEAD` in the container |
| AITER | fork commit `2c71811b32c8ce2e1266aedaec199df7d90f597d` | `git -C /aiter rev-parse HEAD` (do not trust the image's AITER_COMMIT env var) |
| Torch | 2.9.1+rocm7.2.0 | probed |
| Python / Triton / FlyDSL / transformers | 3.10 / 3.7.0+amd.rocm7.2.0 / 0.3.2 / 5.12.1 | second-hand: earlier probe of the same image |
| Model | GLM-5.2-MXFP4 at `${MODEL_DIR}`, read-only | config.json and safetensors index hashed; weight files not hashed |

## Container
```
docker run -d --name ${CONTAINER} -w / --network host --ipc=host --shm-size 32g \
  --device=/dev/kfd --device=/dev/dri --group-add video --group-add render \
  --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
  -v ${BENCH_DIR}:${BENCH_DIR} -v ${MODEL_DIR}:${MODEL_DIR}:ro \
  -e PYTHONNOUSERSITE=1 -e PYTHONUNBUFFERED=1 -e HIP_VISIBLE_DEVICES=0,1,2,3 \
  -e AITER_JIT_DIR=${AITER_JIT_DIR} -e HF_HOME=${HF_HOME} -e HF_HUB_OFFLINE=1 \
  -e SGLANG_OPT_USE_TOPK_V2=false -e SGLANG_TIMEOUT_KEEP_ALIVE=900 \
  -e AITER_USE_FLYDSL_MOE_SORTING=1 -e SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1 \
  ${IMAGE} sleep infinity
```
`AITER_JIT_DIR` was keyed to the image id so a JIT cache is never shared across images.

## Workload (both arms)
| Knob | Value |
|---|---|
| TP / EP | 4 / 4, `--moe-a2a-backend none` (MoE still communicates) |
| DP attention | off: DP1, attention TP4, 16 local Q heads; on: DP4, attention TP1, 64 local Q heads |
| Global C | 4, 8, 16, 20, 24 (local bs = C off, C/4 on) |
| ISL / OSL | 70000 / 10000 |
| Speculative | EAGLE steps 5, draft tokens 6, topk 1; simulated acceptance 3.61 (`match-expected`, `real-draft-token`), seed 1234 |
| KV | FP8 e4m3, page 64, synthetic physically initialised prefix |
| DSA backends | decode flydsl (requested), prefill flydsl, topk aiter |
| Fusions | `--enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope` |
| Memory | `--mem-fraction-static 0.85` |
| Graphs | decode graph bs = local bs (single captured size); target, draft and draft-extend graphs |
| Warmup | 10 iterations, excluded from timing |
| Timing window | full speculative loop + synchronisation + bookkeeping + 7-int cross-rank progress all-gather; excludes load, pool init, capture, bootstrap, warmup |
