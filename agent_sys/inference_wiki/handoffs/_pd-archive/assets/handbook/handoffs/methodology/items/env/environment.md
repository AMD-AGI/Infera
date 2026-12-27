# Environment (placeholder form) - methodology branch

The methodology is hardware- and engine-agnostic. The environment below is where it was exercised on GLM-5.2; each
child handoff lists the exact environment of its own measurements in its `items/env/environment.md`.

## Hardware
- 8-GPU AMD Instinct MI355X servers (gfx950, 288 GiB HBM per GPU), one ionic RDMA NIC per GPU.
- Same-node phase (to 2026-10-21): prefill GPU0-3 and decode GPU4-7 on one `<tuning-node>`, KV over HIP IPC / XGMI
  through Mooncake.
- Cross-node phases (2026-10-21 onward): `<prefill-node> -> <decode-node>` over Mooncake RDMA (rail i <-> rail i for
  P4D4; all 8 rails registered for the 4+4 kit on GPU4-7).
- Offline checks (intake shape capture, header inventory, correctness side checks) on a separate `<tuning-node>` or
  `<node-A>`.

## Software (upstream versions as written in the sources)
| phase | `${IMAGE}` base | shape |
|---|---|---|
| intake findings (2026-09-18 .. 10-08) | sglang 0.5.19.dev20260917+ga9fb1c3238 + local patches | cross-node 1P1D P4D4 (09-18 .. 09-20), then same-node 1P1D P4D4 (from 09-22); offline decode bench |
| v0.5.21 same-node / cross-node | sglang 0.5.21.dev20261008+g11b1fb21de + local patches | 1P1D P4D4, TP4/DP4 DP-attention both legs, EAGLE 5/1/6 |
| DCP4 decode leg | v0.5.22-based image + DCP overlay | PP4xTP1 or TP4/DP4 prefill -> TP4 DCP4 decode |
| 4+4 reproduction and stacking | sglang 0.5.22.dev20261018+g8dee3f6bdb, rebuilt from Infera fdbafb60 `deploy/docker/Dockerfile.sglang` + the teammate's kit patches; a kernel team's decode overlay mounted read-only | PP4xTP1 prefill -> TP4/DP4 DP-attention decode, EAGLE 5/1/6 then K3 |

Model: GLM-5.2-MXFP4 at `${MODEL_DIR}`. ROCm / driver versions are those baked into `${IMAGE}`; not varied.

## Client / workload
- InferenceX AgentX agentic-coding trace replay (InferenceX 918524ff), aiperf 0.12.0, scenario
  `inferencex-agentx-mvp`; `--benchmark-duration 3600 --warmup-requests-per-lane 10 --random-seed 42`.
- Score = total (input incl. cached + output) tok/s divided by all P+D GPUs; recompute from totals under PP / DCP.
- Simulated MTP acceptance in every perf run (`SGLANG_SIMULATE_ACC_LEN` 3.61 or 2.99); never correctness.

## Harness (placeholder)
- `${KIT_DIR}` launcher (prefill + decode + router) and AgentX client; one `<run>.site.env` per run; results under
  `${RUN_DIR}`; ledger and pack-ups under `${WORK}`.
- Agent tooling: Infera PR #208 (agent_sys skills, `astk` CLI); Claude Code skills `llm-pd-bottleneck-finder`,
  `iterative-debug-loop`, `experiment-result-packup`, `open-source-pr`.
