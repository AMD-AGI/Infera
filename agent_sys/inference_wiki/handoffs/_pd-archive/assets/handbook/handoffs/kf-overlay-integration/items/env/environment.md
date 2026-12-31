# Environment (placeholder form)

## KF campaigns (all six)
- 1 x AMD Instinct MI355X (gfx950, 256 CUs, 256 MB MALL, ~8 TB/s HBM, 288 GB) per campaign; three campaigns in parallel
  on GPUs 0-2 of one lent, preemptible `<tuning-node>`; campaign state on shared storage `${WORK}/kf/campaigns/<op>`
  so any node can resume.
- Image: public `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261011` (ROCm 7.2, torch 2.9.1+rocm7.2, triton 3.7.0,
  sglang 11bfd868, aiter e7d2453), the closest image already on the node; KernelForge f107746 (`kernel-agents
  forge-loop`) pip-installed into the image venv; `GPU_TARGET=gfx950`; agent model passed explicitly with `--model`.
- Node-local caches: `SGLANG_JIT_CACHE_DIR`, `FLYDSL_RUNTIME_CACHE_DIR`; `AITER_CONFIG_FMOE` pointed at the image's
  pre-merged MoE config (shared filesystems refused the JIT rename; root-owned runtime merge dirs failed).

## Kernel A/B in the serving image (no server)
- 1 GPU, ~10 min; `${IMAGE}` = the e2e serving image; overlay dir + task drivers + data mounted; env:
  `INFERA_KERNEL_SPARSE=1 INFERA_KERNEL_INDEXER=1 INFERA_KERNEL_MOE=1 SGLANG_OPT_USE_TOPK_V2=false AITER_USE_FLYDSL_MOE_SORTING=1`.

## e2e
- `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches. kf/kd rounds and ppda: SGLang DCP-branch overlay
  commit 93034eba91, aiter 2bb549102 (read in that image). llr rounds: sglang `0.5.22.dev20261018+g8dee3f6bdb`; the
  llr image's aiter commit was not recorded.
- Same-node rounds (kfa/kfb/kfc, kda..kdg): one 8-GPU node per round, prefill GPU0-3, decode GPU4-7, KV over HIP IPC;
  DPA prefill + DPA decode (or DCP4 decode: TP4 EP4 DP1 `--dcp-size 4`), EAGLE 5/1/6, KV fp8_e4m3, AgentX C56, 3600 s,
  A1 (fresh) + A2 (warm), `SGLANG_SIMULATE_ACC_LEN=3.61`.
- Cross-node rounds (ppda, llr): `<prefill-node>` PP4xTP1 prefill -> `<decode-node>` TP4/DP4 DPA decode, 4 + 4 GPUs,
  Mooncake RDMA, AgentX C80 (llr42: C104, EAGLE 3/1/4, simulated acceptance 2.99).
- Overlay: decode leg only; `${KIT_DIR}/overlay` mounted read-only, first on `PYTHONPATH`.
- Model: GLM-5.2-MXFP4 at `${MODEL_DIR}` (78 layers, DSA top-k 2048 / index page 64 / indexer on 21 layers, MoE 257
  experts top-9 hidden 6144, EAGLE MTP).

## Upstream PR validation
- Public `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018` (sglang e9b22a08) with the PR files overlaid and only
  import paths adapted to the image layout; sglang main 2a6c204570 as the main arm.
- #47276: single server TP8, 120k context, concurrency 8. #47278: TP8 DP8 with DP attention, 32k, concurrency 64,
  EAGLE 5/1/6; gsm8k with real acceptance, 3 servers per arm.

## Catalog
- Kernels, campaigns and runs were catalogued in the format of Infera's `kernel-registry` CLI
  (`agent_sys/kernel_registry` on Infera main), in a GLM-5.2 catalog with ~7.1 MB of payloads that was not merged.
  The `handoff:kf-campaign-*` Handoffs list what they ship and what they do not; a shipped file taken from that
  catalog names its source as Infera 7b1c28bf8, an unmerged kernel-catalog commit. The catalog's later redacted
  revision renames the overlay to `infera_kernels` / `INFERA_KERNEL_*`, the names used here.
