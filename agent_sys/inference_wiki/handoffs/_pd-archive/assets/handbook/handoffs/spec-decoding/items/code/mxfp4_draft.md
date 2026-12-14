# mxfp4_draft.patch — online MXFP4 for the GLM-5.x NextN (MTP) draft experts

What: an SGLang patch (two files, `python/sglang/srt/configs/model_config.py` and
`python/sglang/srt/model_loader/weight_utils.py`) against the SGLang v0.5.22-based tree inside `${IMAGE}`. It lets
`--speculative-draft-model-quantization quark_mxfp4` quantize the draft's routed experts online for
`GlmMoeDsaForCausalLMNextN`. Upstream only allowed this for the Qwen3.5 MTP draft. The patch:
- adds `is_glm_moe_dsa_mtp_draft()` (the draft architecture after `_config_draft_model` rewrites it);
- widens the requantization gate in `model_config.py` to Qwen3.5 OR GLM MoE DSA NextN;
- picks the experts prefix per model (`mtp.layers.0.mlp.experts` for Qwen3.5,
  `model.layers.<num_hidden_layers>.mlp.experts` for GLM, whose NextN layer is appended after the decoder layers);
- for GLM, keeps attention (including the DSA indexer), `eh_proj` and `shared_head` in BF16 through Quark
  `source_excludes`.

Why: the draft MoE was BF16 in the checkpoint, and its aiter fused-MoE path had no tuner candidates. We tested
whether MXFP4 beats the FP8 PTPC flag.

How it was applied: the two patched files were bind-mounted read-only over the image's copies, and the decode got
`--speculative-draft-model-quantization quark_mxfp4` (decode env `SGLANG_GLM_NEXTN_MOE_PTPC` unset).

Result on GLM-5.2 (see README, sub-item `draft-quantization`):
- llr34: 47,282 vs llr32 47,447 (-0.3 %, neutral, single run);
- draft memory 6.92 -> 5.07 GB;
- real acceptance K5 3.16-3.42 vs bf16 3.547/3.550 on 12 generic prompts.

**Not used**: the FP8 draft was kept, and InferenceX disallows an MXFP4 draft. Upstream status: not submitted.
