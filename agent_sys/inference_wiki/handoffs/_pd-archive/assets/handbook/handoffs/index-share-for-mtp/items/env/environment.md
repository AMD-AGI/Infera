# Environment (placeholder form)

## Hardware
- Nodes with 8 x AMD Instinct MI355X (288 GB HBM per GPU).
- 4+4 kit runs (llr1, llr3, and the later best stack): `<prefill-node>` GPU4-7 = PP4 x TP1 prefill,
  `<decode-node>` GPU4-7 = TP4 / DP4 DP-attention decode, cross-node, KV over Mooncake RDMA with 8 RDMA NICs
  registered on each node (GID index 1).
- v0.5.21 runs (g4n*, idxf1*, e2*): same-node 1P1D P4D4 on one `<tuning-node>` (prefill GPU0-3, decode GPU4-7,
  TP4/DP4 DP attention on both legs), KV over Mooncake HIP/XGMI.
- v0.5.19 peer run: cross-node 1P1D P8D8, TP8/DP8 DP attention on both legs.

## Software
- `${IMAGE}`: SGLang-based ROCm image + local patches. Generations used:
  - v0.5.19: sglang 0.5.19.dev20260917+ga9fb1c3238 (tilelang DSA in the early runs, triton later).
  - v0.5.21: sglang 0.5.21.dev20261008+g11b1fb21de; the idle-draft fix (local patch; upstream sglang #45156, our duplicate #45483 closed) mounted as a replacement
    `model_executor/runner/eager_runner.py` on the decode.
  - v0.5.22-based (teammate's 4+4 kit): sglang 0.5.22.dev20261018+g8dee3f6bdb; whether it contains the idle fix was
    not verified (no fault observed in llr3 / llr7).
- Model: GLM-5.2 MXFP4 (`${MODEL_DIR}`); checkpoint `config.json` has `index_share_for_mtp_iteration: true`.
- KV cache fp8_e4m3; DSA prefill/decode backend triton (4+4 kit, v0.5.21).

## 4+4 kit (llr3) settings relevant to the lever
- Both legs: `--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1
  --speculative-num-draft-tokens 6` (the prefill carries the decode's EAGLE flags), `--kv-cache-dtype fp8_e4m3`,
  `--dsa-prefill-backend triton --dsa-decode-backend triton`.
- Kit default `--json-model-override-args '{"index_share_for_mtp_iteration":false}'` in the worker script; llr3
  appended `--json-model-override-args {"index_share_for_mtp_iteration":true}` through `PREFILL_EXTRA_ARGS` and
  `DECODE_EXTRA_ARGS` (the later flag overrides).
- Prefill: `--tp-size 1 --pp-size 4`, chunk 8192, HiCache write_back 250 GB/rank, mem 0.88.
- Decode: TP4 / DP4 DP attention, mem 0.92, `SGLANG_SIMULATE_ACC_LEN=3.61` (match-expected, real-draft-token).
- Workload: AgentX closed loop, 3600 s, C80, warm-up 10 per lane.

## v0.5.21 same-node settings (idxf1a / g4n3)
- EAGLE 5/1/6 on decode, triton DSA, OffloaderV2 on the prefill, decode custom all-reduce on, AgentX C56 A1 (fresh)
  + A2 (scored), `DECODE_SIMULATE_ACC_LEN=3.61`.
