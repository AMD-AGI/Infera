# E7 pair 1 (12-14 23:42): diag72394-v3-44d.spec + LYL_DIAG_SPLIT_EQUAL_ONLY=1: a step whose two ranks have different
# token counts is not split (its collectives run on the compute stream, as without the PR).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-v3-44d.spec
PR_ENV+=(LYL_DIAG_SPLIT_EQUAL_ONLY=1)
