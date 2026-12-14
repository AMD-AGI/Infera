# #72381 on nightly 44d15cc43 (12-14): fork branch llying/exp-72381-on-44d15cc 3ee4f6f4c3 = PR head dce94d16af + main
# 44d15cc43 merged (no conflict, no code change). A = the image; B = the PR with VLLM_AUX_STREAM_HIGH_PRIORITY=1 as in
# the 1P1D recipe. The base env's VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 keeps the shared experts on
# aux_stream() at every batch size, so both prefill and decode exercise it.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72381-44d
PR_FILES=(envs.py utils/torch_utils.py)
PR_ENV=(VLLM_AUX_STREAM_HIGH_PRIORITY=1)
UNIT_TESTS=(tests/utils_/test_torch_utils.py)
UNIT_SRC=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/pr72381
LINT=(tests/utils_/test_torch_utils.py vllm/envs.py vllm/utils/torch_utils.py)
