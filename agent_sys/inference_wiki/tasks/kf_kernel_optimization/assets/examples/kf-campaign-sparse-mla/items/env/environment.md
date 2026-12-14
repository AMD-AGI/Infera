# Environment (placeholder form)

## Campaign (kernel optimization)
- Hardware: 1 x AMD Instinct MI355X (gfx950, 256 CUs, 256 MB MALL, ~8 TB/s HBM) per campaign on `<tuning-node>`;
  campaigns of different operators ran in parallel on GPUs 0-2 of the same node. Peak memory of the sparse-MLA
  task ~41 GB (fp32 torch reference).
- Container: public `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261011` (ROCm 7.2, torch 2.9.1+rocm7.2, triton 3.7.0,
  sglang 11bfd868, aiter e7d2453). Chosen as the image already on the node closest to the measurement image
  (torch/triton identical; sglang/aiter commits descendants, checked with `git merge-base --is-ancestor`).
- KernelForge f107746 (`kernel-agents forge-loop`) pip-installed into the image venv; agent model passed with
  `--model` explicitly (the KF default model name did not match the gateway's naming).
- Node-local caches: `SGLANG_JIT_CACHE_DIR` on local disk (shared filesystems refused the JIT rename).
- Campaign state (git repo per campaign + `forge_experiments/`) on shared storage `${WORK}/kf/campaigns/sparse_mla` so a
  preempted campaign resumes on any node.
- Task inputs: 8 workset safetensors (`dsa_sparse_mla_fp8_h64_ckv512_kpe64_topk2048_ps64_bs{8,10,12,14}_ctx{0,1}`),
  0.39-0.69 MB each, md5/sha256 recorded in the kernel catalog.

## Kernel A/B and e2e (integration)
- Serving image `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; sglang tree 93034eba91, aiter 2bb549102).
- e2e: one 8-GPU MI355X node per arm (prefill GPU0-3, decode GPU4-7, same-node P4D4), pure DPA prefill + DPA decode,
  MTP EAGLE 5/1/6, KV fp8_e4m3, DSA decode backend triton, `SGLANG_SIMULATE_ACC_LEN=3.61` (speed only).
  Arms crossed over `<node-A>` and `<node-B>`.
- Workload: AgentX closed loop, concurrency 56, 3600 s per bench, A1 (fresh) + A2 (warm).
- Overlay: `${KIT_DIR}/overlay` mounted into the decode container, `PYTHONPATH=<overlay>`, switch `INFERA_KERNEL_SPARSE=1`
  (plus the indexer and MoE switches for the bundle). Decode leg only.
- Model: GLM-5.2-MXFP4 at `${MODEL_DIR}`.

## Upstream validation (sglang PR #47278)
- Public `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018` with the PR's `triton_sparse_mla.py` (and main's copy for
  the main arm) overlaid; one import adapted to the image layout.
- Single server TP8 DP8 with DP attention, EAGLE 5/1/6, `--max-running-requests 64`, `--cuda-graph-max-bs-decode 8`.
