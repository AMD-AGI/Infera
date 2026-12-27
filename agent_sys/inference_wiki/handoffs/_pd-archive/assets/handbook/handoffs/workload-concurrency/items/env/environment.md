# Environment (placeholder form)

## Hardware
- 8-GPU AMD Instinct MI355X (gfx950, 288 GiB HBM per GPU) servers, one ionic RDMA NIC per GPU.
- Same-node runs: prefill GPU0-3 and decode GPU4-7 on one `<tuning-node>`, KV over HIP IPC / XGMI through Mooncake.
- Cross-node runs: prefill leg on `<prefill-node>`, decode leg on `<decode-node>`, KV over Mooncake RDMA.

## Serving software (`${IMAGE}` = SGLang-based ROCm image + local patches)
| period | base | runs referenced in this handoff |
|---|---|---|
| 2026-09-18 .. 09-23 | sglang 0.5.19.dev20260917+ga9fb1c3238 | C32/C40 composition, real-acceptance C40, t2f P4D4, P8D8 C80, same-node C40 workload stats |
| 2026-10-08 .. 10-21 | sglang 0.5.21.dev20261008+g11b1fb21de, Mooncake transfer engine | e2g/e2j/X1/q1 (same-node P4D4 C40-C52), closed-loop model, first-wave analysis, hc50, tb56 |
| 2026-10-22 .. 10-28 | v0.5.22-based image (+ DCP overlay for ppdc; + a kernel team's decode overlay from llr5 on) | S2 ISL distribution, ppdc sweep, llr1..llr37 (4+4 PP4xTP1 prefill -> TP4/DP4 DPA decode) |

Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`), fp8_e4m3 KV cache, page 64. MTP/EAGLE with simulated acceptance
(`SGLANG_SIMULATE_ACC_LEN=3.61` at EAGLE 5/1/6, 2.99 at K3 = 3/1/4) in every throughput number, except the one
real-acceptance C40 run.

## Client / workload
- InferenceX commit 918524ff, AgentX scenario `inferencex-agentx-mvp`, public trace set
  `semianalysisai/cc-traces-weka-062126` (393 traces), driven by AIPerf (0.12.0) in a client container.
- Full mode: `--benchmark-duration 3600 --warmup-requests-per-lane 10`; fast mode: 1200 / 1.
- Other flags as run: `--trajectory-start-min-ratio 0.25 --trajectory-start-max-ratio 0.75
  --trace-idle-gap-cap-seconds 300 --warmup-grace-period 1800 --random-seed 42 --failed-request-threshold 0.10
  --use-server-token-count --num-dataset-entries 393 --slice-duration 1.0 --stats-interval 30`.
- Score field: `request_metrics.throughput.per_gpu.total_tput_tps`; per chip = total tok/s / (prefill GPUs + decode GPUs).

## Not recorded here
ROCm / driver versions are those baked into `${IMAGE}`; they were not varied by anything in this branch.
