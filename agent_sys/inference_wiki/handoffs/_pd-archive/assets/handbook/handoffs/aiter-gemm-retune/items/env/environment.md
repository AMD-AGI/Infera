# Environment (placeholder form)

## Hardware
- Per node: 8 x AMD Instinct MI355X (gfx950; aiter keys tuned rows by `gfx950`, `cu_num` 256).
- Serving: 4+4 cross-node PD. `<prefill-node>` 4 GPUs (PP4 x TP1) -> `<decode-node>` 4 GPUs (TP4 / DP4 DP-attention),
  KV over Mooncake RDMA on 8 RoCE rails.
- Tuning: `<tuning-node>`, 4 free GPUs of the same model, same image, no serving load on those GPUs.

## Software
- `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches); aiter, hipBLASLt and FlyDSL as built into that image.
  The tuned csvs were produced and consumed with the same image.
- aiter tuner: `csrc/gemm_a16w16/gemm_a16w16_tune.py` (in the image's aiter tree, `/sgl-workspace/aiter`).
- aiter source used for the code read of the lookup/merge rules: a local aiter checkout at commit 5ce8f6218
  (2026-07-21); not verified to be identical to the image's aiter.
- Decode leg also carried a kernel team's decode-kernel overlay (sparse MLA / indexer / MoE) and custom all-reduce;
  the csvs only affect BF16 `a16w16` GEMMs.
- Client: InferenceX AgentX `918524ff94045b3f091115f1051c22a8588edf2b`, trace set cc-traces-weka-062126, 3600 s,
  CONC 96; score `request_metrics.throughput.per_gpu.total_tput_tps`.

## Model
- GLM-5.2 MXFP4 at `${MODEL_DIR}` (DeepSeek-V2 family, DSA attention, MoE E=257 in the fused-MoE kernel, NextN MTP).
- MTP: EAGLE 3/1/4 (K3), `SGLANG_SIMULATE_ACC_LEN=2.99` (timing-only runs), draft experts online FP8
  (`SGLANG_GLM_NEXTN_MOE_PTPC=1`) from llr29 on.

## Serving configuration (decode leg, llr32 / llr35)
- `--json-model-override-args {"index_share_for_mtp_iteration":true} --stream-interval 30 --speculative-num-steps 3
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4`, `--mem-fraction-static` 0.93 (llr32) / 0.95 (llr33+).
- Prefill: PP4 chunk 8192, `--pp-async-batch-depth 1`, `SGLANG_PP_COMM_OVERLAP=1`.
- Mounts added by this lever (decode container only):
  `${KIT_DIR}/aiter_retune/<model>_dpa_bf16_tuned_gemm.csv -> /sgl-workspace/aiter/aiter/configs/model_configs/<same>:ro`,
  `${KIT_DIR}/aiter_retune/<model>_ptpc_bf16_tuned_gemm.csv -> .../model_configs/<same>:ro`.

## Prefill harvest context (llr45)
- Same topology, garble-free settings (PP comm overlap off, decode custom all-reduce off), C104.
