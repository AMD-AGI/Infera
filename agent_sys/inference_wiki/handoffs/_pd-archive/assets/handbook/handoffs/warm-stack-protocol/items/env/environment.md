# Environment (placeholder form)

## Hardware
- Nodes with 8 x AMD Instinct MI355X (gfx950, about 288 GiB HBM each), RoCE NICs (one rail per GPU), host RAM in
  the TB range.
- Same-node series (e2, capacity probes, OffloaderV2, idxf, g4h/g4p/g4c, DCP r2/r4): one 8-GPU node per round
  (`<tuning-node>`; several different nodes over the campaign), prefill GPU0-3, decode GPU4-7, KV over XGMI (HIP IPC
  through Mooncake).
- Cross-node pairs (g4x1, g4x2, g3x1) and the 4+4 A1-only series (llr): `<prefill-node>` GPU0-3 -> `<decode-node>`
  GPU0-3, Mooncake over RDMA (rail i to rail i).
- Teammate rows: 2P1D / 3P1D / 1P1D deployments on `<cluster>` and `<cluster-B>` (12-16 GPUs).
- GPU kernel driver: amdgpu DKMS 6.14.14 (e2 series); OS Ubuntu 24.04, kernel 6.8.

## Software
- e2 series to 10-21 same-node rows: `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches):
  sglang 0.5.21.dev20261008+g11b1fb21de, torch 2.9.1 + ROCm 7.2.0 (HIP 7.2.26015), triton 3.7.0,
  aiter 0.1.23.dev183, Mooncake transfer engine with Mooncake PR #4340 ported.
- DCP4 rows (r2, r4) and the 4+4 llr series: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches), DCP rows
  with the sglang overlay `93034eba91` lineage of our DCP branch.
- Client: InferenceX `918524ff94045b3f091115f1051c22a8588edf2b`, aiperf 0.12.0 (python 3.11 venv from InferenceX
  agentic deps), scenario `inferencex-agentx-mvp`, dataset `semianalysisai/cc-traces-weka-062126` (public HF). The
  teammate verified equivalence with the official `agentx-harness` 1.0.9 preset.
- Diagnostics used: py-spy (scheduler main threads), torch profiler / kineto (decode, 8 steps), KFD sysfs queue
  census, a 10 s GPU telemetry sampler (clocks, power, temperature, PPT residency), decode log step statistics.

## Model
- GLM-5.2 MXFP4 at `${MODEL_DIR}`: DSA sparse attention with an indexer, MoE (256 routed experts), one NextN MTP
  layer used as the EAGLE draft. Served name and paths are deployment-specific.

## Serving configuration relevant to this node
- e2 series (both legs): TP4 + DP-attention 4, `--kv-cache-dtype fp8_e4m3`, page size 64, triton DSA prefill and
  decode backends, `--max-running-requests 64`, `index_share_for_mtp_iteration` false (override JSON).
  Prefill: `--mem-fraction-static 0.85`, `--hicache-size 450` (GB/rank). Decode: `--mem-fraction-static 0.95`
  (2,762,176 KV tokens/rank), EAGLE `5/1/6`, `SGLANG_SIMULATE_ACC_LEN=3.61`. Prefill: no speculative algorithm.
- llr series: PP4 x TP1 prefill + DP-attention 4 decode, EAGLE on both legs (prefill MTP), K3 (3/1/4) from llr27,
  simulated acceptance 2.99.
- Score: `request_metrics.throughput.per_gpu.total_tput_tps` (PD: total over prefill + decode GPUs, 8 for 4+4).
