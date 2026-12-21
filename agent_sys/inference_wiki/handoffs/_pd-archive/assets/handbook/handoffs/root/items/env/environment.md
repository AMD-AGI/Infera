# Environment (placeholder form) - root of the PD-AgentX knowledge base

The knowledge itself is engine- and hardware-agnostic where tagged [agnostic]. Below is where it was measured on
GLM-5.2. Each child handoff lists the exact environment of its own runs in its `items/env/environment.md`.

## Hardware
- 2 x 8-GPU AMD Instinct MI355X servers (gfx950, 288 GiB HBM per GPU).
- One 400 Gb/s RoCEv2 ionic RDMA NIC per GPU; rails physically isolated (NIC_k reaches only NIC_k on the peer);
  GPU_n <-> NIC_n NUMA-local.
- Placements used:
  - same-node 1P1D on one `<tuning-node>`: prefill GPU0-3, decode GPU4-7, KV over HIP IPC / XGMI through Mooncake;
  - cross-node 1P1D `<prefill-node> -> <decode-node>`, 4 GPUs per leg, KV over Mooncake RDMA (rail i <-> rail i for
    P4D4; all rails registered for the 4+4 kit).
- Score denominator: all 8 P+D GPUs.

## Software (upstream versions as written in the sources)
| phase | dates | `${IMAGE}` (SGLang-based ROCm image + local patches) | shape |
|---|---|---|---|
| 1 | 09-18 .. 09-23 | sglang 0.5.19.dev20260917+ga9fb1c3238 | 1P1D P4D4 TP4/DP4 DPA both legs, cross-node then same-node |
| 2 | 10-09 .. 10-19 | sglang 0.5.21.dev20261008+g11b1fb21de | same-node 1P1D P4D4 |
| 3 | 10-19 .. 10-22 | same v0.5.21 base | cross-node P4D4, rail i <-> i |
| 4 | 10-21 .. 10-23 | v0.5.22-dev base + DSA-DCP overlay `93034eba91` | DCP4 / DPA4 decode, then PP4 x TP1 prefill |
| 5 | 10-23 .. 10-28 | sglang 0.5.22.dev20261018+g8dee3f6bdb, rebuilt from Infera `fdbafb60` `deploy/docker/Dockerfile.sglang` + the teammate's kit patches; a kernel team's decode overlay mounted read-only | 4+4 PP4 x TP1 prefill -> TP4/DPA4 decode |

- ROCm 7.2 (baked into `${IMAGE}`). Mooncake `faae8dd4` + port of Mooncake PR #4340; later + destination-local-rail
  and `MC_IB_TIMEOUT` patches (teammate).
- Infera Rust router (kv-aware policy) + etcd v3.5.14.
- Model: GLM-5.2-MXFP4 at `${MODEL_DIR}` (MoE, MLA + DSA sparse attention, NextN MTP draft); KV cache FP8 E4M3.

## Client / workload
- InferenceX `918524ff` AgentX agentic-coding trace replay driven by AIPerf; 3600 s window, 10 warm-up requests per
  lane; score field `request_metrics.throughput.per_gpu.total_tput_tps`.
- Simulated MTP acceptance in every perf run: `SGLANG_SIMULATE_ACC_LEN` 3.61 (EAGLE 5/1/6) or 2.99 (EAGLE 3/1/4).

## Harness (placeholders)
- `${KIT_DIR}`: launcher for prefill + decode + router and the AgentX client; one `<run>.site.env` per run layered on
  its parent; results under `${RUN_DIR}`; ledger and pack-ups under `${WORK}`.
- Agent tooling: Infera PR #208 agent_sys skills (`astk` CLI), task package `pd_agentx_tuning`, skill
  `pd-agentx-tuning`.
