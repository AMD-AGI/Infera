# Environment (placeholder form)

## Hardware
- Nodes: 8-GPU AMD Instinct MI355X (gfx950, 288 GiB HBM per GPU) servers, one ionic RDMA NIC per GPU (GPU n <-> NIC n
  NUMA-local).
- Cross-node sweeps: prefill leg on `<prefill-node>`, decode leg on `<decode-node>`, KV over Mooncake RDMA
  (rail i <-> rail i for P4D4 DPA; all 8 rails registered for the 4+4 kit).
- Same-node sweeps: prefill GPU0-3 and decode GPU4-7 on one `<tuning-node>`, KV over HIP IPC / XGMI through Mooncake.

## Deployments swept
| label | shape | serving software |
|---|---|---|
| t2f | 1P1D P4D4 cross-node, TP4/DP4/EP1 DPA both legs, mem 0.85, chunk 32768, max-running 128, HiCache ratio 1.5, EAGLE 5/1/6 | sglang 0.5.19.dev20260917+ga9fb1c3238 based `${IMAGE}` |
| P8D8 | 1P1D P8D8 cross-node, TP8/DP8/EP1 DPA both legs, mem 0.85, max-running 256, graph max bs 256, HiCache ratio 1.5, EAGLE 5/1/6, custom AR on | same v0.5.19 base |
| e2c / e2j / q1 / G4 | 1P1D P4D4 same-node, TP4/DP4 DPA both legs, EAGLE 5/1/6 (q1: decode max_running 96, prefill mem 0.88) | sglang 0.5.21.dev20261008+g11b1fb21de based `${IMAGE}`, Mooncake transfer engine |
| G3 / G4 cross-node | 1P1D P4D4 cross-node, TP4/DP4 DPA, OffloaderV2, GTT HiCache 260 GB/rank (sglang PR #42553), decode mem 0.95, max_running 96 | same v0.5.21 base |
| ppdc | PP4xTP1 prefill (shortest-prefill-first, HiCache write_back, no OffloaderV2) + TP4 DCP4 decode (mem 0.88) | v0.5.22-based `${IMAGE}` + DCP overlay |
| llr (4+4 kit) | PP4xTP1 prefill (chunk 8192, HiCache 250 GB write_back, shortest-prefill-first, SGLANG_PP_COMM_OVERLAP=1) -> TP4/DP4 DPA decode (EAGLE 5/1/6 then K3 3/1/4, decode mem 0.93-0.95, custom AR on), GPU4-7 on each node | v0.5.22-based `${IMAGE}` (SGLang v0.5.22 base + local patches) + a kernel team's decode overlay |

Simulated MTP acceptance in every run: `SGLANG_SIMULATE_ACC_LEN=3.61` (EAGLE 5/1/6) or 2.99 (K3).

## Client / workload
- InferenceX AgentX agentic-coding trace replay (InferenceX commit 918524ff, trace set cc-traces-weka-062126) driven by
  AIPerf inside a client container in `${IMAGE}` on the prefill node.
- `CONC` lanes, `DURATION=3600`, `WARMUP_PER_LANE=10`, `AIPERF_FAILED_REQUEST_THRESHOLD=0.10`,
  `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID=true` (session id for router prefix affinity).
- Score = total (input incl. cached + output) tok/s divided by all P+D GPUs.

## Not recorded here
ROCm / driver versions are those baked into `${IMAGE}`; they were not varied by this lever.
