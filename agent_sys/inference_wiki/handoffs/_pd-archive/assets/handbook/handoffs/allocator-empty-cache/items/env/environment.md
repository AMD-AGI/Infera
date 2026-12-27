# Environment (placeholder form)

| Item | Value |
|---|---|
| Hardware | 8 x AMD MI355X per node, 288.0 GiB HBM per GPU (rocm-smi) |
| Shape | same-node P4D4 on one node: prefill GPUs 0-3, decode GPUs 4-7 (`<tuning-node>`); runs spread over node-A / node-B / node-C of the same class |
| Driver | amdgpu 6.14.14 (main nodes); amdgpu 6.16.13 on the other node class (S2f, S2o), which needed `HSA_ENABLE_SDMA=0` on both legs |
| Image | `${IMAGE}` = SGLang v0.5.22-dev-based ROCm image with Mooncake PR #4340, plus a read-only overlay of the local DSA DCP/PD branch at sglang `ab7a898b77` + patches 01-03 |
| PyTorch | 2.9.1+rocm7.2.0 (allocator env prefix `PYTORCH_HIP_ALLOC_CONF`) |
| Port target (not run) | sglang `e9b22a0818` (later DPA4 stack image) |
| Model | GLM-5.2-MXFP4 at `${MODEL_DIR}`, fp8_e4m3 KV, EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61` |
| Decode | TP4 EP4 DP1 `--dcp-size 4`, `--mem-fraction-static 0.85/0.87/0.88/0.92`, cuda graph max bs 96, max running 96, context 1M, custom all-reduce on, index_share on; env `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1 SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1 SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1 SGLANG_LOG_DECODE_SEQ_LENS=1` |
| Prefill | PP4 x TP1, chunk 8192, HiCache on |
| KV transfer | Mooncake RDMA, decode ranks pinned to rails 0-3 (`DISAGG_IB_DEVICE` map) |
| Workload | InferenceX `918524ff` AgentX trace dataset, C80, 1800 s, warm-up 10 per lane, seed 42 |
| Metric | tok/s/chip = total tok/s / 8 GPUs (prefill 4 + decode 4) |
| Dates | 2026-10-22 .. 2026-10-23 (UTC) |
