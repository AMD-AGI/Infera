# E7 pair 2 (12-14 23:42): diag72394-v3-44d.spec with VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=6 instead of 4096: every eager
# step with at least 3 tokens per rank is split, so the MoE collectives of eager steps all run on the comm stream.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-v3-44d.spec
PR_ENV=(VLLM_ROCM_MOE_SPLIT_AG_RS=1 VLLM_ROCM_MOE_SPLIT_AG_RS_CHUNKS=3 VLLM_ROCM_MOE_SPLIT_AG_RS_MIN_TOKENS=6
        VLLM_ROCM_MOE_SPLIT_AG_RS_SHARED_EXPERTS=1)
