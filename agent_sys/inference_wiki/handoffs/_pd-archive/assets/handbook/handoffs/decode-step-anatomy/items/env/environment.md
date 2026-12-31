# Environment (placeholder form)

## Hardware
- Nodes with 8 x AMD Instinct MI355X (gfx950, ~288 GiB HBM each), RoCE NICs.
- Offline decode bench (2026-10-08): one node `<tuning-node>`, decode model on GPU 4-7 (the deployment's decode GPUs);
  a second container on GPU 0-3 ran shape-only (eager) points concurrently - timings from those are contaminated.
- Live step anatomy (2026-10-24): `<prefill-node>` GPU 4-7 (PP4 x TP1 prefill) -> `<decode-node>` GPU 4-7
  (TP4/DP4 DP-attention EAGLE decode), KV over Mooncake RDMA.
- DCP context-scaling bench (2026-10-21): one node, mixed (non-PD) 4-GPU server, DCP4 decode.

## Software
- Offline bench: `${IMAGE}` (SGLang ROCm image + local patches), sglang `0.5.19.dev20260917+ga9fb1c3238`, AITER
  `4ad99832`, triton 3.7.0. The image was verified identical to the deployment's by RootFS layer DiffIDs.
- Offline tool: an in-repo decode bench that drives SGLang `TpModelWorker` + `EAGLEWorkerV2` directly (no HTTP server,
  scheduler or PD path), real weights, real EAGLE, CUDA-graph capture/replay as the server does, synthetic KV,
  simulated acceptance. Three ports were needed for this sglang: published-context initialisers,
  `is_startup_weight_load_overlap`, and setting `can_run_decode_cuda_graph` in the DP metadata (without it "graph ON"
  ran eager).
- Live anatomy: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches), sglang `0.5.22.dev20261018+g8dee3f6bdb`,
  the Infera PD example kit (release v0.3.1 + [the kit patch of gap-analysis-vs-reference](../../../gap-analysis-vs-reference/items/code/sglang_2p1d_glm5.2.reference-kit.patch),
  derived from Infera 06796e13) + the teammate's PP4 kit + decode hooks + the custom decode kernel overlay; torch profiler via
  `/start_profile`.
- DCP bench: SGLang v0.5.22-based DCP overlay (sglang branch commit 93034eba91), custom all-reduce on.

## Model
- GLM-5.2 MXFP4 at `${MODEL_DIR}` (DeepSeek-V2 family, MLA + DSA sparse attention, MoE, one MTP/NextN layer).
- 78 decoder layers: 0-2 dense MLP, 75 MoE with 257 experts (8 routed + 1 fused shared per token), hidden 6144,
  MoE intermediate 2048 (512 per rank at MoE TP4), vocab 154,880 (38,720 per rank in the lm-head).
- DSA: indexer on 21 layers (0, 1, 2, 6, 10, ..., 74), top-2048 selected tokens, fp8 index-K cache; sparse MLA over
  fp8 KV (512 + 64 per token), page 64.

## Serving configuration (offline bench = deployment decode leg of the 2026-09 C40 pack-up)
- `--tp-size 4 --ep-size 1 --enable-dp-attention` (moe_a2a none), EAGLE `--speculative-num-steps 5
  --speculative-num-draft-tokens 6 --speculative-eagle-topk 1`, `--accept-length 3.61` (simulated).
- `--kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.85 --max-running-requests 64 --chunked-prefill-size 32768`.
- `--dsa-prefill-backend triton --dsa-decode-backend triton --dsa-topk-backend sgl-kernel`,
  `--json-model-override-args '{"index_share_for_mtp_iteration":true}'`.
- `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion --disable-custom-all-reduce`.
- Resolved `speculative_attention_mode=prefill`.

## Live configuration (llr7)
- Decode TP4/DP4 DP-attention, EAGLE 5/1/6, custom all-reduce on, `SGLANG_OPT_USE_TOPK_V2=false`, custom decode kernel
  overlay mounted, `SGLANG_SIMULATE_ACC_LEN=3.61`; AgentX C80, 3600 s, score = total tok/s per GPU over 8 GPUs.
