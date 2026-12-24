# Environment (placeholder form)

## KF campaign (2026-10-24, two segments)

| item | value |
|---|---|
| hardware | one AMD Instinct MI355X (gfx950, 256 CUs, 256 MB MALL, ~8 TB/s HBM) on a lent `<kf-node>`; one GPU per campaign, other GPUs ran other campaigns |
| container | the production-like SGLang ROCm image KF ran in (the DPA campaigns of 10-20/21 used the public `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261011`: torch 2.9.1+rocm7.2, triton 3.7.0); the image identity of THIS campaign is not recorded per campaign in the kernel catalog ("missing: per-campaign immutable image identity") |
| KernelForge | f107746, `kernel-agents forge-loop`, pip-installed into the image venv; agent model passed explicitly with `--model` (KF ignores `ANTHROPIC_MODEL`) |
| fellow / gate | `hip-fellow`, `--snr-threshold 60` (driver reports 100 dB only for identical slot sets AND identical K-write bytes) |
| campaign id | 9518d5d2 (base commit 9cfa39a8, driver sha256 1680a017, program.md sha256 9e6071d0) |
| segment 1 | 2026-10-24 09:01 -> 18:36 (status completed), 35 agent calls, recorded LLM cost 161.67 USD, best iter 4 (published 16:25) |
| segment 2 | 2026-10-24 18:38 -> cut by the end of the node lease (status left "running"), 18 agent calls, recorded cost 93.06 USD, best iter 10 (published 23:21), next iteration would have been 11 |
| JIT cache | `SGLANG_JIT_CACHE_DIR` must be node-local and writable (sglang `load_jit` publishes builds with rename(), which an NFS home refuses); the driver takes it from `KF_JIT_CACHE_DIR` |

## Kernel A/B in the serving image (2026-10-24/25)

| item | value |
|---|---|
| image | `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches (sglang tree 93034eba91, aiter 2bb549102, torch 2.9.1+rocm7.2.0, triton 3.7.0) |
| run | GPU 0 of an e2e node, no server: pristine and KF candidate through the same `driver.py` (CUDA graph, 4 index pools per replay) |

## e2e rounds

| rounds | image | topology | MTP | bench |
|---|---|---|---|---|
| kfb3 / kfc1 (2026-10-24) | `${IMAGE}` (as above) + the KF overlay on the decode leg | same-node P4D4 on one 8-GPU MI355X node per round (prefill GPU0-3 TP4/DP4, decode GPU4-7 TP4/DP4 DPA, KV over HIP IPC), dpax1 config; kfb3 on `<node-C>`, kfc1 on `<node-D>` (node pseudonyms follow the one map shared by all KF handoffs) | EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61` | AgentX trace (public cc-traces dataset), C56, 3600 s, A1 fresh + A2 warm |
| llr21/llr21r/llr22 (2026-10-25), llr37/llr37r/llr42 (2026-10-27) | `${IMAGE_B}` = SGLang v0.5.22-based image whose tree predates upstream commit 693d333 (old module layout of the fused indexer) + the same overlay mechanism | PD 4+4 cross-node: `<prefill-node>` GPU4-7 PP4 -> `<decode-node>` GPU4-7 TP4/DP4 DPA, a teammate's kit + our hooks, Mooncake RDMA | llr22: EAGLE 5/1/6 sim 3.61; llr42: EAGLE 3/1/4 (K3) sim 2.99 | AgentX, C80 (llr22) / C104 (llr42), 3600 s, A1 only |

Model: GLM-5.2-MXFP4 at `${MODEL_DIR}`; KV cache fp8_e4m3; DSA decode backend triton; `index_share_for_mtp_iteration`
on (21 indexer layers per TARGET_VERIFY); decode CUDA graphs on.

Secrets needed (names only): the KF agent gateway key (read at runtime from the agent CLI settings, never written to
disk), cluster login for the lent node.
