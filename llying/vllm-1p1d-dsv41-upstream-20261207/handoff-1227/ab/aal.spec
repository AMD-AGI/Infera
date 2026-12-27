# aal (12-13 18:30): the A/A control again with pr_ab4.sh (prefill 2048 prompts), to size the noise of the longer workload.
# pr_ab spec: A/A control. Both arms run the image as shipped (no PR files, no switch); "pr" is just the arm started 90 s
# later. Decode came out about 1% lower on the later arm for both #72385 and #72394, on either half of the node; this
# measures the arms' bias with no change at all.
IMG=vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72394-main
PR_FILES=()
