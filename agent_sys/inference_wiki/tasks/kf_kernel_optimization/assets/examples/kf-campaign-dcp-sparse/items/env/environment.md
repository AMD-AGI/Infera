# Environment (placeholder form)

## KF campaign (kernel optimization), 2026-10-23 13:00Z .. 10-24 ~05Z
- Hardware: 1 x AMD Instinct MI355X (gfx950, 256 CUs, 256 MB MALL, ~8 TB/s HBM) per campaign. The DCP sparse campaign ran
  on GPU 1 of a lent `<tuning-node>` of another cluster (the DCP indexer campaign on GPU 2 of the same node); after a
  preemption both resumed on a second lent node. Campaign state lived on shared storage (`${WORK}/kf/campaigns/dcp_sparse`).
- Container: public `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261011` (ROCm 7.2, torch 2.9.1+rocm7.2, triton 3.7.0).
  The task kernel file is a standalone copy of the v0.5.22-overlay kernel (sglang 93034eba91,
  `kernels/ops/attention/dsa/triton_sparse_mla_decode.py` + the DCP entry), so the campaign image's own sglang version does
  not enter the measurement except through triton/torch.
- KernelForge f107746 (`kernel-agents forge-loop`), fellow `triton-fellow`, `--gpu-target gfx950 --gpu-type mi355x`,
  agent model passed explicitly with `--model`. SNR threshold 30.0 (immutable per campaign; the driver adds an LSE bound).
- Node-local `SGLANG_JIT_CACHE_DIR` (shared storage refused the JIT rename).
- Task inputs: generated deterministically inside `driver.py` (seed 20261023), no data blobs. KV shard 2,365,184 x 576 fp8
  per pool, 8 pools for timing.

## Kernel A/B in the serving image (no server), 2026-10-24
- `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches, with the sglang source tree overlay 93034eba91 (the DCP branch).
- Pristine vs KF iter5 with the task driver (CUDA-graph timing, 8 KV shards), GPU 0 of the e2e node `<node-B>`.

## e2e rounds (same-node P4D4), 2026-10-23 .. 10-24
- One 8-GPU MI355X node per round: prefill GPU0-3, decode GPU4-7, KV over Mooncake on the same node (the pack-up records HIP IPC; not re-verified; the decode envs set
  `MC_DISABLE_HIP_TRANSPORT=1` and an RDMA device filter). `<node-B>`:
  kda1 / kdc1 / kde1; `<node-C>`: kdg1; `<node-A>`: kdb1; `<node-D>`: kdf1 (one node map for all KF handoffs, see
  handoff kf-overlay-integration).
- Prefill: PP4 x TP1 (`--pp-size 4`, layer partition 20,20,20,18), triton DSA, fp8 KV, HiCache (write_back, 260 GB),
  chunked prefill 8192, shortest-prefill-first, EAGLE 5/1/6, mem 0.88.
- Decode (the leg the kernel is on): `--tp-size 4 --ep-size 4 --dcp-size 4` (DP1, no DP attention), triton DSA decode,
  `--kv-cache-dtype fp8_e4m3`, mem 0.88, `--max-running-requests 96`, `--cuda-graph-max-bs-decode 96`,
  `--cuda-graph-bs-decode 1 2 4 8 12 16 24 32 40 48 64 80 96`, EAGLE 5/1/6, `index_share_for_mtp_iteration=true`,
  tokenizer/detokenizer workers 4/4, aiter allreduce fusion; env `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1`, `SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1`,
  `SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1`, `SGLANG_OPT_USE_TOPK_V2=false`,
  `SGLANG_SIMULATE_ACC_LEN=3.61` (+ `SGLANG_SIMULATE_ACC_METHOD=match-expected`, `..._TOKEN_MODE=real-draft-token`).
- Overlay: `${KIT_DIR}/overlay` mounted read-only into the decode container, `PYTHONPATH=<overlay>`, switches
  `INFERA_KERNEL_DCP_SPARSE` / `INFERA_KERNEL_DCP_INDEXER` (the DPA switches 0). The dryrun token diff vs the base round
  was exactly the mount + `PYTHONPATH` + switch envs.
- Workload: AgentX closed loop, concurrency 56, 3600 s per bench, A1 (fresh) then A2 (warm); score = total tok/s per GPU.
- Model: GLM-5.2-MXFP4 at `${MODEL_DIR}` (78 layers, DSA top-2048, MLA kv_lora 512 + rope 64, EAGLE MTP).
