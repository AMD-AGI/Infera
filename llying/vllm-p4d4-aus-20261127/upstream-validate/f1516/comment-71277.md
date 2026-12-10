Thanks for the review. Following feedback that this changes the shared naive DP dispatch but was validated on one model, the MXFP4 dispatch is now opt-in per model as well as per deployment:

- `FusedMoEConfig.allow_mxfp4_dispatch` (default False) has to be set by the model; only `deepseek_v32/amd/model.py` sets it, for GLM-5.x (`glm_moe_dsa`). DeepSeek-V3.2 and every other model keep the BF16 dispatch even with `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1`.
- Checked on the latest ROCm nightly (c0e35334) with GLM-5.2-MXFP4 DP4 MTP3: with the switch on, all 75 MXFP4 MoE layers on all 4 ranks take the MXFP4 dispatch, none with it off; the MTP layer (BF16 experts) keeps the BF16 path. Decode step p50 −1.9% / −3.0%, GSM8K unchanged.
- Also fixed the `ty` error from the new pre-commit hook on main.

The description has the details.
