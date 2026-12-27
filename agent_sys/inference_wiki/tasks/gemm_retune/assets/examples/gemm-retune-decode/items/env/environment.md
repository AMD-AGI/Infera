# Environment (placeholder form)

## Hardware
- Per node: 8 x AMD Instinct MI355X (gfx950). aiter keys tuned rows by `gfx` = `gfx950` and `cu_num` = 256.
- Serving (A/B runs): 4+4 cross-node PD, `<prefill-node>` 4 GPUs -> `<decode-node>` 4 GPUs, KV over Mooncake RDMA
  on 8 RoCE rails.
- Tuning: `<tuning-node>`, 4 free GPUs of the same model, root container of the same image, no serving load.

## Software
- `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches (aiter, hipBLASLt and FlyDSL as built into it; the
  aiter commit of this image was not recorded; other v0.5.22 images in this campaign carry aiter 2bb549102, and
  e7d2453 is the v0.5.21 image's aiter). Both csvs were tuned and served with this one image.
- Tuner: `/sgl-workspace/aiter/csrc/gemm_a16w16/gemm_a16w16_tune.py` inside `${IMAGE}`.
- Code read of merge / lookup / padding / tuner CLI: a local aiter checkout at 5ce8f6218 (2026-07-21). It was NOT
  diffed against the image's aiter (read it with `git -C /sgl-workspace/aiter rev-parse HEAD`); re-read the cited functions in your
  image.
- Client: InferenceX AgentX `918524ff94045b3f091115f1051c22a8588edf2b`, CONC 96, 3600 s; score =
  `request_metrics.throughput.per_gpu.total_tput_tps` (tok/s/chip over 8 GPUs).

## Model and decode configuration (llr29 .. llr35)
- GLM-5.2 MXFP4 at `${MODEL_DIR}` (DSA/MLA attention, MoE, NextN MTP).
- Prefill: PP4 x TP1, chunk 8192, `--pp-async-batch-depth 1`, `SGLANG_PP_COMM_OVERLAP=1`.
- Decode: TP4 / DP4 DP-attention; `--speculative-num-steps 3 --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4` (EAGLE 3/1/4, "K3"), `SGLANG_SIMULATE_ACC_LEN=2.99` (timing-only runs),
  `--json-model-override-args {"index_share_for_mtp_iteration":true}`, `--stream-interval 30`,
  `--mem-fraction-static` 0.93 (llr29, llr32) / 0.95 (llr33, llr35), draft experts online FP8
  (`SGLANG_GLM_NEXTN_MOE_PTPC=1`), decode custom all-reduce on, a kernel team's decode-kernel overlay
  (sparse MLA / indexer / MoE) via `PYTHONPATH`, `SGLANG_OPT_USE_TOPK_V2=false`.
- Mounts added by this lever (decode container only, read-only):
  `${WORK}/aiter_retune/<model>_dpa_bf16_tuned_gemm.csv` and `${WORK}/aiter_retune/<model>_ptpc_bf16_tuned_gemm.csv`
  -> `/sgl-workspace/aiter/aiter/configs/model_configs/<same name>`. `AITER_CONFIG_GEMM_BF16` unset.

## Run ids
- llr29 = K3 + FP8 draft stack (reference of csv #1); llr32 = llr29 + csv #1; llr33 = llr32 + decode mem 0.95
  (reference of csv #2); llr35 = llr33 + csv #2; llr35r = replicate of llr35. Dates 2026-10-26 / 10-27 (UTC).
