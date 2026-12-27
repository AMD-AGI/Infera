# pr_ab spec: #72381 (optional high-priority auxiliary stream, VLLM_AUX_STREAM_HIGH_PRIORITY), on the latest ROCm nightly.
# main = the image; pr = main + the PR's files, switch on. Both arms run the 1P1D recipe's
# VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 (pr_ab common env), so the shared experts use the aux stream in
# prefill and decode steps alike.
IMG=vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72381-main
PR_FILES=(envs.py utils/torch_utils.py)
PR_ENV=(VLLM_AUX_STREAM_HIGH_PRIORITY=1)
