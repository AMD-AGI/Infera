# #72394 diagnosis (12-14 18:30, experiment E2 pair 1): the first ABA (cr-UB1-060-aba-72394-72385) gave prefill -5.1%
# (drift +0.3%), against +16..20% measured on AUS (12-13) with the same test. Same configurations as pr72394-44d.spec
# (A = the image), except that B mounts a diagnostic copy of split_ag_rs.py (overlay/diag-72394: the PR's file plus
# logs only) instead of the PR's: which stream the slices' collectives use (and the compute stream's CU mask), how often
# a layer is split, and why a step at or above MIN_TOKENS is not split. No extra server arguments: the "prefill"
# workload repeats the first ABA's.
IMG=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72394-44d
PR_FILES=(envs.py model_executor/layers/fused_moe/modular_kernel.py model_executor/layers/fused_moe/runner/shared_experts.py
          models/deepseek_v4/amd/model.py)
PR_EXTRA=("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/diag-72394/split_ag_rs.py|/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/split_ag_rs.py|-")
PR_ENV=(VLLM_ROCM_MOE_SPLIT_AG_RS=1 VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3 VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=4096
        VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1)
