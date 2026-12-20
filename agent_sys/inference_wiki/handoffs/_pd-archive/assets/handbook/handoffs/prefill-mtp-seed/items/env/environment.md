# Environment (placeholder form)

## Hardware
- Nodes with 8 x AMD Instinct MI355X (gfx950, ~288 GiB HBM each), RoCE NICs, host RAM in the TB range.
- Teammate rows (a4/a5, PP4 C64/C32): a second cluster `<cluster-B>` and `<cluster>`; 2P1D = two prefill instances
  (TP4, DP4 attention) on `<node-A>` + one decode (TP8, DP8 attention) on `<node-B>`, 16 GPUs; 1P(PP4)+1D = 12 GPUs.
  Throughput per GPU counts all GPUs of the deployment.
- Our rows: cross-node `<prefill-node>` GPU0-3 -> `<decode-node>` GPU0-3, Mooncake RDMA (dcpx rounds); same-node debug
  rounds on one 8-GPU node `<tuning-node>` (prefill GPU0-3, decode GPU4-7).

## Software
- `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches): teammate a4/a5 rows, our g4x1 / idxf1b / dbge6a code
  reads and counters.
- `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches) with the DCP overlay = sglang commit `93034eba91`
  (branch head read for mode N: `ae529c96bf`): our dcpx rows; teammate PP4 rows and the 4+4 kit used a v0.5.22-based
  image as well.
- Mooncake transfer engine (KV transfer backend), aiter, triton DSA backends.
- Upstream references: sglang #39378 (Fix disagg PP MTP for GLM-5.2, merged 2026-09-19), sglang #44322 (mixed DCP4,
  accept length 3.47), InferenceX multi-node recipes (EAGLE 5/1/6 on prefill and decode).
- Client: InferenceX AgentX (closed loop, multi-turn), score = per-GPU total throughput.

## Model
- GLM-5.2 MXFP4 at `${MODEL_DIR}`: DSA (sparse) attention with an indexer, MoE, 78 decoder layers + 1 NextN MTP layer.

## Serving configuration relevant to this node
- Decode: `--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1
  --speculative-num-draft-tokens 6` (K3 stacks: 3/1/4), `SGLANG_SIMULATE_ACC_LEN=3.61` (K3: 2.99) in perf runs.
- Prefill before the fix: no speculative flags (`speculative_algorithm None`). After: the same flags as the decode,
  `--max-running-requests 64` (our DCP rounds), PP4 x TP1 with `SGLANG_PP_LAYER_PARTITION=20,20,20,18` in the 4+4 kit.
- KV dtype fp8_e4m3, Mooncake transfer, prefill HiCache on.
