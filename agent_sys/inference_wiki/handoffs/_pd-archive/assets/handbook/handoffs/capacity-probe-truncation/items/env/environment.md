# Environment (placeholder form)

| Item | Value |
|---|---|
| Hardware | 8 x AMD Instinct MI355X (gfx950) per node, 288 GiB HBM per GPU (309,220,868,096 B); amdgpu driver 6.14.14 |
| Shape (2026-10-13 arms) | same-node 1P1D P4D4 on one `<tuning-node>`: prefill GPUs 0-3, decode GPUs 4-7; each arm on a different node of the same class (node-A ... node-E) |
| Parallelism | both legs TP4 / DP4 with DP-attention; truncated leg with 8 experts: EP4 (2 local experts/rank); 128 experts: EP1 |
| KV transfer | Mooncake over RDMA (ionic NICs, per-GPU `--disaggregation-ib-device` map, `MC_GID_INDEX=1`, `MC_DISABLE_HIP_TRANSPORT=1`, `MC_ENABLE_DEST_DEVICE_AFFINITY=1`) |
| Image | `${IMAGE}` = SGLang v0.5.21-based ROCm image + local patches; base `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261008` (ROCm 7.2.0). Session-wide runtime mounts on both legs (non-blocking KV-events publisher, an MLA forward config fix, Mooncake conn registration log) + the truncation patch on the reduced leg |
| Model | GLM-5.2-MXFP4 at `${MODEL_DIR}` (78 layers, 256 routed experts, top-8, sigmoid, 1 NextN layer), fp8_e4m3 KV, triton DSA prefill/decode backends |
| Prefill | mem 0.88, chunked prefill 32768, max running 64, HiCache 450 GB/rank write_through, io kernel, page_first, ratio 1.5, `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`, `index_share_for_mtp_iteration=false` |
| Decode | mem 0.95, max running 96, EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61` (perf only) |
| Workload | AgentX trace (agentic multi-turn, mean ISL ~145k, OSL ~1k) at C48 (A1 fresh unscored, flush decode then prefill caches, A2 scored; A3 at C52 where run), 3600 s per bench |
| Metric | tok/s/chip = `request_metrics.throughput.per_gpu.total_tput_tps` (total tok/s / 8 GPUs) |
| Telemetry | 5 s /metrics sampler on both legs, all DP ranks (`token_usage`, queue depths, `max_total_num_tokens`, retractions) |
| Origin kit (2026-09-23) | cross-node `<prefill-node> -> <decode-node>`, GPUs 0-3 each, TP4/DP4/DP-attention/EP4, MTP off, HiCache off, mem 0.85, max running 64, SGLang v0.5.19-based image; fixed 4096/1024 at C32 |
| Dates | 2026-09-23 (origin kit), 2026-10-13 (one-leg arms), packed 2026-10-14 |
