# pr_ab spec: #72389 (keep speculative draft models out of the DSV4.1 a4w4 opt-in), on the latest ROCm nightly. Both arms
# run VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1 (pr_ab common env): on main the DSpark draft MoE (E128) also takes a4w4; with
# the PR it keeps a8w4. No switch: the PR arm only mounts the PR's file. The draft acceptance length per workload comes
# from the servers' spec-decode counters (pr_ab3 /metrics dumps), plus GSM8K.
IMG=vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72389-main
PR_FILES=(model_executor/layers/fused_moe/config.py)
WORKLOADS="decode prefill gsm8k"
