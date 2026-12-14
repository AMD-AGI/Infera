# Environment (placeholder form) — GLM-5.2 case study, all phases

Per-phase details are in each child handoff's `items/env/environment.md`. This file lists what was common and what
changed along the campaign.

## Hardware (all phases)
- 2 nodes, each 8 x AMD Instinct MI355X (gfx950, 288 GiB HBM per GPU).
- 8 rail-isolated RDMA NICs per node (400 Gb/s each, RoCEv2, GID index 1); host NIC user library mounted into the
  containers.
- Placements used:
  - same-node 1P1D P4D4: prefill GPU0-3, decode GPU4-7 on one node, KV over Mooncake HIP IPC / XGMI (Phase 2,
    part of Phase 1 and 3);
  - cross-node 1P1D: `<prefill-node>` -> `<decode-node>`, 4 GPUs per leg, KV over Mooncake RDMA with GPU i -> NIC i
    rail pinning (Phases 1, 3, 4, 5);
  - teammate shapes (second-hand): P8D8, P8D4, 3P1D, 2P1D (16 GPUs), 4+4.
- Score denominator = all GPUs of both legs (8 for P4D4 / 4+4).

## Software by phase
| phase | `${IMAGE}` (SGLang-based ROCm image + local patches) | notable components |
|---|---|---|
| 1 (09-18..09-23) | v0.5.19-based (base `lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260917`) | aiter `4ad998328`; ROCm 7.2.0; Mooncake as shipped |
| 2 (10-09..10-19) | v0.5.21-based (upstream `11b1fb21de`, base `...v0.5.21-rocm720-mi35x-20261008`) | aiter 0.1.23.dev183; torch 2.9.1+rocm7.2.0; triton 3.7.0; Mooncake `faae8dd4` + port of Mooncake PR #4340 |
| 3 (10-19..10-22) | same v0.5.21-based image | file-mounted sglang PR #42553 (host pool), PR #45483 (idle-path fix; closed 2026-10-27 as a duplicate of the open sglang #45156), PR #45484 (OffloaderV2 `is_shuffled`) |
| 4 (10-21..10-23) | v0.5.22-dev based + DSA-DCP overlay `93034eba91` | Mooncake + destination-local-rail / `MC_IB_TIMEOUT` diffs; decode empty_cache patch |
| 5 (10-23..10-28) | v0.5.22-based rebuilt from Infera commit `fdbafb60` (reports `0.5.22.dev20261018+g8dee3f6bdb`) | ROCm 7.2; kernel overlay (decode), aiter BF16 GEMM csvs, teammate 4+4 kit (`${KIT_DIR}`) |

- Router: Infera Rust router with etcd v3.5.14 discovery (kv-aware; R1 / R2 / prefill session affinity in the
  later phases).
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`): MoE, MLA + DSA sparse attention, NextN MTP draft layer; KV cache fp8_e4m3.
- MTP: EAGLE 5/1/6 (`SGLANG_SIMULATE_ACC_LEN=3.61`) until 10-26, then EAGLE 3/1/4 (`SGLANG_SIMULATE_ACC_LEN=2.99`).

## Workload and measurement
- InferenceX `918524ff` AgentX replay of `cc-traces-weka-062126` (agentic coding, long multi-turn contexts; ISL p50
  ~72k, mean ~115-125k at the operating points), aiperf client, 3600 s scored window, 10 warm-up requests per lane.
- Score = `request_metrics.throughput.per_gpu.total_tput_tps` (input incl. cache hits + output, per GPU).
- All scores use simulated MTP acceptance; correctness was gated separately (and failed for the final stack as run).
- Outputs on node-local `${WORK}` in Phase 5 after a shared-filesystem quota hit.
