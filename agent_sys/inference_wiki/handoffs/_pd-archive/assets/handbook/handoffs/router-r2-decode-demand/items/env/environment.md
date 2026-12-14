# Environment (placeholder form)

## Our A/B (ppda1 vs ppda3, 2026-10-23)
- Hardware: two 8x MI355X nodes, cross-node 4+4:
  - prefill on `<prefill-node>` GPU0-3;
  - decode on `<decode-node>` GPU0-3;
  - KV over Mooncake RDMA, per-GPU rails.
- Prefill: PP4 x TP1 (one DP rank), HiCache write_back, KV cache fp8_e4m3, mem fraction 0.88, MTP (EAGLE), simulated
  acceptance.
- Decode: TP4 with DP-attention 4, MTP (EAGLE), mem fraction 0.95, simulated acceptance `SGLANG_SIMULATE_ACC_LEN=3.61`.
- Router: Infera Rust router (`infera-router` via `python3 -m infera.server --router-backend rust`), `--router-policy kv-aware`,
  `INFERA_PD_DP_RANK_AFFINITY=false`. ppda3 adds only `-e INFERA_R2_DECODE_DEMAND=on` on the router container.
- Image: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; sglang overlay 93034eba91; Mooncake with local
  destination-pinning patch). The router binary inside it accepted the branch env name `INFERA_R2_DECODE_DEMAND`.
- Workload: AgentX (InferenceX 918524ff), C80, 3600 s scoring window after warm-up, score = total tok/s per GPU (8 GPUs).

## Reference kit (teammate; reproduced on our nodes as llr1 = 37,392)
- Image `${IMAGE}` built from Infera fdbafb60 `deploy/docker/Dockerfile.sglang` (sglang 0.5.22.dev20261018+g8dee3f6bdb).
- The router CLI `--decode-input-demand on` is hard-coded in the kit's engine launch script. The router `--help` lists
  `--decode-input-demand <off|shadow|on>` (env `INFERA_DECODE_INPUT_DEMAND`, default off).

## Teammate runs (second-hand)
- Shapes:
  - P8D8 and P8D4 (8-GPU TP-DPA prefill; DPA decode of 8 or 4 ranks);
  - 3P1D (3x TP4 prefill + TP8/DPA8 decode, v0.5.21);
  - 1P1D and 4+8 (PP4 prefill + TP8/DPA decode, v0.5.22).
- Hardware: same GPU type, on `<cluster>` and on a second cluster.
- Router: Infera PR #188 (R2), PR #213 (decode request weight).

## Upstream components as written in the sources
- Infera: PR #188 e54e9c62 (2026-10-19, R2 as `--decode-input-demand`); PR #213 (`--decode-request-weight`,
  commits e923f90c / 3ad7527c).
- SGLang v0.5.21 / v0.5.22 (ROCm builds); Mooncake transfer engine; AIPerf 0.12.0 (server-metrics export).
