# Environment (placeholder form)

## Hardware
- 8-GPU AMD Instinct MI355X (gfx950, 288 GiB HBM per GPU) servers, one ionic RDMA NIC per GPU (GPU n <-> NIC n
  NUMA-local).
- Same-node phase (v0.5.21, to 2026-10-21): prefill GPU0-3 and decode GPU4-7 on one `<tuning-node>`, KV over HIP IPC /
  XGMI through Mooncake.
- Cross-node phases (2026-10-21 onward): prefill leg on `<prefill-node>`, decode leg on `<decode-node>`, KV over
  Mooncake RDMA (rail i <-> rail i for P4D4 DPA; all 8 rails registered for the 4+4 kit on GPU4-7).
- Correctness / acceptance side checks: a separate single-node TP4/DP4 server (`<node-A>`).

## Software per phase
| phase | `${IMAGE}` base | shape |
|---|---|---|
| v0.5.21 same-node / cross-node | sglang 0.5.21.dev20261008+g11b1fb21de + local patches, Mooncake transfer engine | 1P1D P4D4, TP4/DP4 DPA both legs, EAGLE 5/1/6 |
| DCP4 decode leg | v0.5.22-based image + DCP overlay | PP4xTP1 or TP4/DP4 prefill -> TP4 DCP4 decode |
| 4+4 reproduction and stacking (llr) | sglang 0.5.22.dev20261018+g8dee3f6bdb, rebuilt from Infera fdbafb60 `deploy/docker/Dockerfile.sglang` + the teammate's kit patches; a kernel team's decode overlay (KF) mounted read-only | PP4xTP1 prefill (chunk 8192, HiCache 250 GB/rank) -> TP4/DP4 DPA decode, EAGLE 5/1/6 then K3 (3/1/4) |

Model: GLM-5.2-MXFP4 at `${MODEL_DIR}`. Upstream references used by the flow: sglang PR #42553 (GTT HiCache), Infera PR
#208 (agent_sys skills), Infera PR #209 (ATOM recipe analysis), Infera PR #210 (reference v0.5.22 4+4 PD example kit), Infera PR #188 (router R2 `--decode-input-demand`),
InferenceX main 7ca692b9 (rules read 2026-10-27).

## Client / workload
- InferenceX AgentX agentic-coding trace replay (InferenceX commit 918524ff) driven by AIPerf in a client container.
- `CONC` lanes, `DURATION=3600`, `WARMUP_PER_LANE=10`; score = total (input incl. cached + output) tok/s divided by all
  P+D GPUs.
- Simulated MTP acceptance in every perf run: `SGLANG_SIMULATE_ACC_LEN=3.61` (EAGLE 5/1/6) or 2.99 (K3).

## Run harness (placeholder)
- `${KIT_DIR}/engine/up.sh` (prefill + decode + router), `${KIT_DIR}/engine/agentx/agentx.sh` (client), one
  `<run>.site.env` per run, results under `${WORK}/runs/<run>/`.

## Not recorded here
ROCm / driver versions are those baked into `${IMAGE}`; they were not varied by this method.
