# E8 pair 2 (12-14 23:42): diag72394-v3-44d.spec + LYL_DIAG_COMM_STREAM=high: the comm stream comes from PyTorch's
# high-priority stream pool (priority -1).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-v3-44d.spec
PR_ENV+=(LYL_DIAG_COMM_STREAM=high)
