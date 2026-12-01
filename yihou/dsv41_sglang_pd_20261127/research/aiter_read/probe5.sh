cd /sgl-workspace/aiter
echo "==== 2stage log"; grep -rn "2stage\b.*default\|default for\|using 2stage" aiter/*.py aiter/ops/flydsl/*.py 2>/dev/null | head
echo "==== fused_moe resolve call sites"; grep -n "resolve_activation_dtype(\|gate_up_interleave\b.*=\|swiglu_limit" aiter/fused_moe.py | head -60
echo "==== tuner interleave/swiglu"; grep -n "interleave\|swiglu_limit\|gate_mode\|AITER_BF16_FP8_MOE_BOUND" csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py | head -50
sed -n 1925,1945p csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
echo "==== sglang interleave"; cd /sgl-workspace/sglang/python/sglang
grep -rn "SGLANG_USE_AITER_MOE_GU_ITLV\|gate_up_interleaved\s*=" --include=*.py srt | head -20
grep -rn "AITER_CONFIG_FMOE\|AITER_BF16_FP8_MOE_BOUND" --include=*.py --include=*.sh . | head
grep -rn "swiglu_limit" --include=*.py srt/models/deepseek_v4*.py 2>/dev/null | head -5; ls srt/models | grep -i deepseek
