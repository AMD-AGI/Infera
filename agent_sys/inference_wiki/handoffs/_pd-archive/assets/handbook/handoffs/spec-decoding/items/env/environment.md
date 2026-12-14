# Environment (speculative-decoding branch)

## E2E runs (llr series, 2026-10-23 .. 2026-10-28)
- Hardware: AMD Instinct MI355X (gfx950), 8 GPUs per node. Prefill on GPU4-7 of `<prefill-node>`, decode on GPU4-7 of
  `<decode-node>` (cross-node, 4+4). 8 RDMA NICs per node, all registered with the Mooncake transfer engine
  (`MC_GID_INDEX=1`).
- Image: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; SGLang `e9b22a0818` per the sibling handoff
  `context-resend-decode-radix`).
- Model: GLM-5.2 MXFP4 at `${MODEL_DIR}`. 78 decoder layers + 1 NextN MTP layer (`model.layers.78`). Target routed
  experts MXFP4 (a4w4); the draft's routed experts BF16 (E = 257) in the checkpoint. KV cache fp8_e4m3.
  Model config `index_share_for_mtp_iteration` defaults to true.
- Kit: the teammate's 4+4 PD kit (one site env file per run) with our hooks. The decode mounts a kernel team's
  decode-kernel overlay (`PYTHONPATH`, sparse MLA / indexer / MoE switches on).
- Prefill: PP4 x TP1, chunk 8192, `--pp-async-batch-depth 1`, `SGLANG_PP_COMM_OVERLAP=1`, EAGLE flags identical to
  the decode, `--json-model-override-args {"index_share_for_mtp_iteration":true}`.
- Decode: TP4 / DP4 DP-attention, EP1, custom all-reduce on, `--stream-interval 30`, `SGLANG_OPT_USE_TOPK_V2=false`,
  `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`, mem fraction 0.93 (llr24-llr32) / 0.95 (llr33 on).
- Speculation: EAGLE 5/1/6 (K5) up to llr26, EAGLE 3/1/4 (K3) from llr27, on both legs. Draft experts FP8 PTPC
  (`SGLANG_GLM_NEXTN_MOE_PTPC=1`, decode env only) from llr29.
- Acceptance: simulated. Decode env `SGLANG_SIMULATE_ACC_LEN` 3.61 (K5) / 2.99 (K3),
  `SGLANG_SIMULATE_ACC_METHOD=match-expected`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`.
- Benchmark: InferenceX AgentX client, commit 918524ff94045b3f091115f1051c22a8588edf2b, dataset
  cc-traces-weka-062126. 3600 s, warm-up 10 per lane, CONC 80 / 96 / 104. Score = total tok/s per GPU (8 GPUs).

## Offline real-acceptance and MXFP4-draft measurements (2026-10-26)
- One separate MI355X `<tuning-node>`, 4 GPUs, same `${IMAGE}`.
- Single server TP4 / DP4 DP-attention, triton DSA backends, chunk 32768, max running 256, mem 0.85, graph max bs 64,
  EAGLE K/1/K+1, no simulation, `--disable-custom-all-reduce`.
- MXFP4 draft: the two files of `items/code/mxfp4_draft.patch` bind-mounted, `--speculative-draft-model-quantization
  quark_mxfp4`.

## Earlier facts in this branch
- SGLang v0.5.19 base `a9fb1c3238` (0.5.19.dev20260917): NextN shared-expert fusion fix, decode custom AR garble,
  the teammate's decode radix opt-in patch.
- SGLang v0.5.21 base `11b1fb21de` (0.5.21.dev20261008): PD hook decode-radix guard, decode host-receive reading.
- Upstream SGLang main `4142235c2b` (2026-09-24): upstream status of decode radix / HiCache with speculation
  (teammate research, second-hand).

## Upstream components referenced
- SGLang PRs: #40263 (merged), #40857 (merged 2026-10-14), #40681, #37725, #32170, #36686, #38292, #40238 (merged), #43407, #43781,
  #32574, #35694, #45483 (idle-draft backend fix; closed 2026-10-27 as a duplicate of the open sglang #45156; see `index-share-for-mtp`).
- SGLang issues: #32459, #28771.
- aiter (fused-MoE tuner; BF16 GEMM tuning via model_configs csv).
- Mooncake transfer engine (RDMA).
