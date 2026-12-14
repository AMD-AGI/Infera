# Environment (placeholder form) for phase 5 (llr1..llr53)

| item | value |
|---|---|
| nodes | 2 nodes, `<prefill-node>` -> `<decode-node>`, cross-node; GPU4-7 (one 4-GPU quad) on both for every llr run |
| GPU | 8 x AMD MI355X (gfx950, 288 GiB HBM) per node; 4 per leg; score denominator = 8 GPUs |
| fabric | 8 RDMA NIC rails per node, 400 Gb/s each, rail-isolated; RoCEv2 GID index 1; dma-buf registration on; all 8 rails listed to Mooncake |
| image | `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches, rebuilt for this phase from Infera commit fdbafb60 `deploy/docker/Dockerfile.sglang` with default build args (same recipe as the teammate's kit) |
| SGLang | reported 0.5.22.dev20261018+g8dee3f6bdb |
| ROCm / aiter | ROCm 7.2 base image and its aiter; from llr32 on, two aiter BF16 tuned-GEMM csvs (75 + 49 rows) mounted into aiter `model_configs` on the decode |
| Mooncake | faae8dd4 + RDMA diffs (destination-local rail, configurable RC ACK timeout) |
| router | infera Rust router, kv-aware, prefill session affinity, R1 guard release at completion, R2 decode input demand (`--decode-input-demand`) |
| kit | the teammate's 2P1D kit with the 4+4 PP4 diff (`${KIT_DIR}`), plus our role-scoped hooks: `PREFILL_EXTRA_ARGS`, `DECODE_EXTRA_ARGS`, `PREFILL_ENV_EXTRA`, `DECODE_ENV_EXTRA`, `DECODE_MOUNT_EXTRA`, `DECODE_CUSTOM_AR` (empty = kit unchanged); prefill `deepseek_v2.py` PP fix mounted |
| decode overlay | kernel overlay (sparse MLA, indexer logits / top-k, MoE) mounted read-only, loaded through `PYTHONPATH` + sitecustomize, per-kernel env switches; from llr5 on |
| model | GLM-5.2-MXFP4 (`${MODEL_DIR}`; public HF `amd/GLM-5.2-MXFP4`): MoE, DSA sparse attention + indexer, NextN MTP draft layer; FP8 E4M3 KV |
| MTP | EAGLE 5/1/6 with simulated acceptance 3.61 (llr1..llr26, llr28), EAGLE 3/1/4 with simulated acceptance 2.99 (llr27 and later) |
| benchmark | InferenceX 918524ff AgentX agentic-coding replay, 3600 s, 10 warm-up requests per lane, one fresh deployment per point, A1 only (no A2 replicate stage) |
| work dirs | `${WORK}` node-local run directory on the prefill node from llr21r on (a shared filesystem hit quota and lost one result JSON); compact results copied to shared storage afterwards; `${RUN_DIR}` per run |
| supervision | node-side guard (stops the benchmark client when the decode stops batching or logs a fatal) from 10-24 on; a run queue with a stop file kept the nodes busy between runs |

Per run: a cold bring-up of 10-15 min (weights, pinned HiCache pools, JIT, graph capture) + the 60-min benchmark +
teardown on one node pair (llr1..llr53 plus replicates over 2026-10-23..28).
