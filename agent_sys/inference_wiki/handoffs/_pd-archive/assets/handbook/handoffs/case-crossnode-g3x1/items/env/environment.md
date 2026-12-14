# Environment (phase 3, 2026-10-19 .. 2026-10-22)

| item | value |
|---|---|
| nodes, cross-node | `<prefill-node>` (prefill GPU0-3, also etcd, router, AgentX client) and `<decode-node>` (decode GPU0-3), plain ssh |
| nodes, same-node | `<node-A>`, `<node-B>`, `<node-C>`, `<node-D>` (batch-scheduled 8-GPU nodes of the same type); prefill GPU0-3, decode GPU4-7 |
| GPU | 8 x AMD MI355X per node |
| kernel / amdgpu | 6.8.0-107-generic / 6.14.14 |
| host RAM | 2751 GB per node |
| GTT aperture | `mem_info_gtt_total` 1477 GB per GPU (read on one same-node node) |
| RDMA | 8 x ionic (Pensando, libionic 1.0.54 (package build -149)) + one mlx5 NIC; ionic rails physically isolated (ionic_i reaches only ionic_i); `MC_GID_INDEX=1` |
| rail probe | both ends on ionic_k: local-NUMA GPU ~38.3-38.6 GB/s, cross-NUMA 27.5-29.6 GB/s, CPU DRAM 8.3-11.8 GB/s, tcp 0.09 GB/s |
| image | `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches): sglang 0.5.21.dev upstream 11b1fb21de + local diff; Mooncake faae8dd4 + Mooncake PR #4340 port |
| file-mounted patches | sglang PR #42553 host pool (`mem_cache/pool_host/common.py`); idlefix PR #45483 (closed as duplicate of #45156; `model_executor/runner/eager_runner.py`); OffloaderV2 `is_shuffled` PR #45484 (`utils/offloader.py`, prefill only); local: mooncake `conn.py` transfer queue + per-call log, non-blocking kv_events publisher, prefill non-final event, forward_mla_rocm absorb-cfg off |
| launcher | `python3 -m infera.engine.sglang` (Infera wrapper; SGLang server args pass through), router `python3 -m infera.server --router-backend rust --discovery-backend etcd` with etcd v3.5.14 |
| model | `${MODEL_DIR}` = GLM-5.2-MXFP4 (256 experts) |
| bench | AgentX 3600 s, 10 warm-up requests per lane; score = `request_metrics.throughput.per_gpu.total_tput_tps` |
| protocol | A1 fresh stack -> `POST /flush_cache` on both legs -> A2 (scored); A3/A4 = higher-concurrency warm benches on the same stack |
| acceptance | `SGLANG_SIMULATE_ACC_LEN=3.61` (`SGLANG_SIMULATE_ACC_METHOD=match-expected`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`) on decode |
| ROCm | the timing shim was built against ROCm 7.0.2 headers; the image's full ROCm/torch/aiter versions are not recorded in this phase's pack-up |
