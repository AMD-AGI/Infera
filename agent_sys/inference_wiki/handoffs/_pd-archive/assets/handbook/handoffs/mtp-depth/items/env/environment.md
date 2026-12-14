# Environment (MTP depth runs, 2026-10-26)

## E2E (llr24 reference, llr27 K3)
- Hardware: AMD Instinct MI355X (gfx950). Prefill <prefill-node> GPU4-7, decode <decode-node> GPU4-7 (cross-node, 4+4).
  8 RDMA NICs per node, all registered with the Mooncake transfer engine (`MC_GID_INDEX=1`).
- Image: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; built 2026-10-23).
- Model: GLM-5.2 MXFP4 at `${MODEL_DIR}` (NextN MTP draft in BF16 at the time of llr24/llr27).
- Kit: the teammate's 4+4 PD kit (site env file per run, `run_llr`-style launcher) with our hooks; decode carries a
  kernel team's decode-kernel overlay (`PYTHONPATH` mount, sparse MLA / indexer / MoE switches on).
- Prefill: PP4 x TP1, chunk 8192, `--pp-async-batch-depth 1`, `SGLANG_PP_COMM_OVERLAP=1`,
  `--json-model-override-args {"index_share_for_mtp_iteration":true}`, EAGLE flags as the decode.
- Decode: TP4 / DP4 DP-attention, EP1, `--mem-fraction-static 0.93`, `--stream-interval 30`, custom all-reduce on,
  `SGLANG_OPT_USE_TOPK_V2=false`, `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`, max running 64 per rank, verify CUDA graph
  bs list 1-8, 10-32 step 2, 40-64 step 4 (27 sizes).
- Benchmark: InferenceX AgentX client, commit 918524ff94045b3f091115f1051c22a8588edf2b, dataset
  semianalysisai cc-traces-weka-062126, CONC 96, 3600 s, warm-up 10 per lane; score = total tok/s per GPU (8 GPUs).
- Acceptance: simulated (`SGLANG_SIMULATE_ACC_LEN` 3.61 / 2.99, `SGLANG_SIMULATE_ACC_METHOD=match-expected`,
  `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`).

## Offline real-acceptance measurement
- One separate 4-GPU MI355X <tuning-node>, same `${IMAGE}`.
- Single server TP4 / DP4 DP-attention, EP1, KV fp8_e4m3, triton DSA prefill/decode backends, chunk 32768,
  max running 256, mem 0.85, graph max bs 64, EAGLE K/1/K+1, bf16 draft, `--disable-custom-all-reduce`,
  no `--enable-fused-qk-norm-rope` / `--enable-aiter-allreduce-fusion`, no simulation.
- Requests: 40 AgentX-style synthetic chats built from the cc-traces corpus (aiperf-like Shakespeare filler, context
  <= 100k tokens, ignore_eos, max_tokens 32-1024) and 16 real coding prompts; client concurrency 8.

## Upstream components referenced
- SGLang (EAGLE speculative path; simulated acceptance in `python/sglang/srt/speculative/spec_utils.py`).
- InferenceX (golden AL file `inferencex-e2e/infx/golden_al_distribution/glm5.2_mtp.yaml`; synthetic acceptance in
  srt-slurm `synthetic_acceptance.py`), commit ae21092e6379f68e7a5891748deea918823d0b72 for the code read.
- ROCm/ATOM commit 661ef7661eef0d804d2b52d81ed41d80aeaf9fdb (rejection sampler code read).
