# pr72394c (12-13 17:10): the same spec, rerun with pr_ab3.sh (--pid=host, staggered start): r1 (pr_ab.sh, simultaneous start, container PIDs equal) gave PR -3.1% while r2b (pr_ab2.sh) gave +17.0%; main was 78.2k / 78.4k in both.
# pr_ab.sh spec: #72394 (split AG/RS overlap, stacked on #70331) + the comm stream fix (fork llying/exp-split-comm-prio
# 33bd5563a6 3e16358f79), on the latest ROCm nightly. main = the image; pr = main + #70331 + #72394 + fix, switch on with
# the 1P1D recipe's settings (3 slices, >= 4096 tokens summed over the DP ranks, shared experts in the windows).
IMG=vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72394-main
PR_FILES=(envs.py model_executor/layers/fused_moe/modular_kernel.py model_executor/layers/fused_moe/runner/shared_experts.py
          model_executor/layers/fused_moe/split_ag_rs.py models/deepseek_v4/amd/model.py)
PR_ENV=(VLLM_ROCM_MOE_SPLIT_AG_RS=1 VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3 VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096
        VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1)
