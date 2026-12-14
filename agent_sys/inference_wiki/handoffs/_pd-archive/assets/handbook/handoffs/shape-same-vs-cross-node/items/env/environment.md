# Environment (placeholder form)

| item | same-node placement | cross-node placement |
|---|---|---|
| nodes | one `<tuning-node>` (the C56 reference was replicated on three different nodes) | `<prefill-node>` -> `<decode-node>` |
| GPUs | 8 x AMD MI355X (288 GB HBM) per node; prefill GPU0-3, decode GPU4-7 | prefill GPU0-3 on `<prefill-node>`, decode GPU0-3 on `<decode-node>` |
| NUMA | prefill on NUMA0, decode on NUMA1 | both legs on NUMA0 (GPU_n <-> NIC_n NUMA-local) |
| KV transport | Mooncake HIP transport (GPU IPC over XGMI) | Mooncake RDMA, ionic NIC rail i <-> rail i |
| RDMA fabric | (not used) | 8 x Pensando ionic 400 Gb/s per node, rails physically isolated; IPv6-only GIDs (`MC_GID_INDEX=1`); host `libionic.so` bind-mounted into the containers |
| host | kernel 6.8, amdgpu 6.14.14, host RAM ~2.75 TB | same |

Software (both placements, identical):
- `${IMAGE}` = SGLang v0.5.21-based ROCm image + local patches (sglang upstream 11b1fb21de + local diff),
  Mooncake faae8dd4 + Mooncake PR #4340 port; ROCm version of the image not recorded (timing shim built against
  ROCm 7.0.2 headers). The image was `docker load`ed per node and got a different
  local image ID on some nodes; JIT caches keyed by image ID had to be seeded under the new ID.
- Upstream sglang PRs used: #42553 (GTT HiCache host pools), #45483 (idle-batch attention fix; closed 2026-10-27 as a duplicate of the open sglang #45156), #45484 (OffloaderV2
  keeps `is_shuffled`).
- v0.5.19-era rows (09-22 / 09-23): an SGLang 0.5.19.dev20260917+ga9fb1c3238 based image.

Model and serving config:
- GLM-5.2-MXFP4 at `${MODEL_DIR}` (DSA sparse attention, MoE 256 routed experts, MTP head), fp8_e4m3 KV.
- 1P1D P4D4; TP4 / DP4 DP-attention on both legs; decode EAGLE 5/1/6 with `SGLANG_SIMULATE_ACC_LEN=3.61`.
- prefill: mem 0.90, chunk 32768, HiCache 260 GB/rank (GTT host pools, `HSA_USERPTR_FOR_PAGED_MEM=0`), OffloaderV2
  group 4 / num-in-group 1 / prefetch step 1 (g3x1: group 3).
- decode: mem 0.95, max_running 96, custom all-reduce on, tokenizer / detokenizer workers 4 / 4,
  `index_share_for_mtp_iteration=true` + idle-batch fix.
- Router: KV-aware, `PD_DP_RANK_AFFINITY=1`.
- Mooncake env rendered in BOTH placements by the harness defaults: `MC_DISABLE_HIP_TRANSPORT=1`,
  `MC_ENABLE_DEST_DEVICE_AFFINITY=1`, `MC_GID_INDEX=1`; only `MC_TE_FILTERS` differed (no-match name vs `ionic_0..3`).

Bench: AgentX closed loop, 3600 s profiling window, 10 warm-up requests per lane, client on the prefill node;
A1 = fresh stack, A2 = after `POST /flush_cache` on both legs. Score = `request_metrics.throughput.per_gpu.total_tput_tps`
over 8 GPUs.
