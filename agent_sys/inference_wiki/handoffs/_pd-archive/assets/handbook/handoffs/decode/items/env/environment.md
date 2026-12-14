# Environment (placeholder form)

## Hardware
- Nodes with 8 x AMD Instinct MI355X (gfx950, ~288 GiB HBM each), 8 RoCE NICs (one rail per GPU), host DRAM used for
  prefill HiCache.
- Same-node runs (2026-10, SGLang v0.5.21 era): `<node-A>` GPU 0-3 prefill -> GPU 4-7 decode, KV over Mooncake HIP/XGMI.
- Cross-node runs: v0.5.19 sweep (2026-09) `<prefill-node>` GPU 2-5 -> `<decode-node>` GPU 2-5; final 4+4 stack
  (2026-10-23..28) `<prefill-node>` GPU 4-7 -> `<decode-node>` GPU 4-7, KV over Mooncake RDMA on all 8 rails.
- Teammate data (second-hand) came from other shapes: 2P1D and 3P1D with a TP8/DP8 decode, P8D8, aggregated TP4, and
  partly another cluster.

## Software
- `${IMAGE}` = SGLang ROCm image + local patches. Upstream versions as written in the runs:
  - v0.5.19 era: sglang `0.5.19.dev20260917+ga9fb1c3238`.
  - v0.5.21 era: sglang `0.5.21.dev20261008+g11b1fb21de`, Mooncake transfer engine.
  - v0.5.22 era (final stack): sglang `0.5.22.dev20261018+g8dee3f6bdb` + Infera PD example kit 06796e13 +
    the teammate's PP4 kit diff + a decode post-import hook (custom AR switch) + a custom decode kernel overlay +
    two retuned aiter BF16 GEMM csv files.
  - DCP runs: SGLang v0.5.22-based DCP overlay (sglang branch commit 93034eba91).
- Router: Infera router (Rust backend), kv-aware prefill pick, `--decode-input-demand on` (R2) on the final stack.
- Workload: AgentX agentic-coding replay, InferenceX `918524ff`, 10 warm-up requests per lane, 3600 s measured,
  closed loop at concurrency C; score = total tok/s (input incl. cache hits + output) / all P+D GPUs.

## Model
- GLM-5.2 MXFP4 at `${MODEL_DIR}`: MLA + DSA sparse attention (indexer on 21 of 78 layers, top-2048), MoE (75 MoE
  layers, 257 experts incl. fused shared), one MTP/NextN layer; KV fp8_e4m3, page 64.

## Decode leg of the final stack (llr37, C104)
- `--tp-size 4 --dp-size 4 --enable-dp-attention --ep-size 1`, `--max-running-requests 256` (64 per rank),
  `--cuda-graph-max-bs-decode 256` (clipped to 64 per rank), `--mem-fraction-static 0.95`, `--tokenizer-worker-num 4`.
- EAGLE 3/1/4 (`--speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`), draft MoE FP8
  (`SGLANG_GLM_NEXTN_MOE_PTPC=1`), `SGLANG_SIMULATE_ACC_LEN=2.99` (timing only).
- `--kv-cache-dtype fp8_e4m3 --dsa-prefill-backend triton --dsa-decode-backend triton`,
  `--json-model-override-args '{"index_share_for_mtp_iteration":true}'`, `--enable-fused-qk-norm-rope
  --enable-aiter-allreduce-fusion`, decode custom all-reduce ON (kit default is `--disable-custom-all-reduce`),
  `--stream-interval 30`, `SGLANG_OPT_USE_TOPK_V2=false`, `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`.
- Prefill: PP4 x TP1, chunk 8192, `SGLANG_PP_COMM_OVERLAP=1`, `--pp-async-batch-depth 1`, HiCache 250 GB per rank
  write_back, shortest-prefill-first, mem 0.88.
