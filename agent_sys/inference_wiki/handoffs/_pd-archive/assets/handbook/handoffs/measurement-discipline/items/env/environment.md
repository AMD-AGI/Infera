# Environment (placeholder form)

## Hardware
- Nodes with 8 x AMD Instinct MI355X (gfx950, about 288 GiB HBM each), one RoCE NIC rail per GPU.
- Same-node series (v0.5.21, 2026-10-10..21): one `<tuning-node>` per round, several different nodes over the
  campaign; prefill GPU0-3, decode GPU4-7, KV over XGMI via the Mooncake HIP transport.
- 4+4 cross-node series (llr runs, 2026-10-23..28): `<prefill-node>` GPU4-7 (one PP4 x TP1 prefill instance) ->
  `<decode-node>` GPU4-7 (TP4 + DP-attention 4 decode), Mooncake RDMA with 8 rails registered.
- Teammate rows (second-hand): other nodes of `<cluster>`, aggregated and PD deployments.

## Software
- Same-node series: `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches): sglang
  0.5.21.dev20261008+g11b1fb21de, torch 2.9.1 + ROCm 7.2.0, triton 3.7.0, aiter 0.1.23.dev183, Mooncake with PR #4340
  ported.
- 4+4 series: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches) with the Infera router (R2
  `--decode-input-demand`, Infera #188); decode kernel overlay mounted read-only (see `kf-decode-overlay`).
- Early series (2026-09-18..23): `${IMAGE}` (SGLang v0.5.19-based ROCm image + local patches), sglang
  0.5.19.dev20260917+ga9fb1c3238.
- Client: InferenceX `918524ff`, aiperf 0.12.0, scenario `inferencex-agentx-mvp`, dataset
  `semianalysisai/cc-traces-weka-062126`, 3600 s, 10 warm-up requests per lane, seed 42.
- Measurement tooling (ours, desensitized in `items/command`): dryrun renderer, per-leg token diff, live audit
  (server_info + docker inspect vs config), log census, one-line run summary from the AgentX JSON and the server-metrics
  CSV, 5 s `/metrics` sampler, decode log step statistics.

## Model
- GLM-5.2 MXFP4 at `${MODEL_DIR}`: DSA sparse attention with an indexer, MoE (256 routed experts), one NextN MTP layer
  used as the EAGLE draft.

## Serving configuration of the runs quoted
- Same-node: both legs TP4 + DP-attention 4, `--kv-cache-dtype fp8_e4m3`, page 64, prefill HiCache, decode EAGLE
  5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61`.
- 4+4 (llr37 best stack): prefill PP4 x TP1, chunk 8192, `--pp-async-batch-depth 1`, `SGLANG_PP_COMM_OVERLAP=1`,
  HiCache write_back 250 GB/rank; decode TP4/DPA4, mem 0.95, custom all-reduce on, `--stream-interval 30`, EAGLE
  3/1/4 on both legs, `index_share_for_mtp_iteration` true, `SGLANG_SIMULATE_ACC_LEN=2.99`; C104.
- Score: AgentX `request_metrics.throughput.per_gpu.total_tput_tps`, PD total over 8 GPUs (verify the denominator).
