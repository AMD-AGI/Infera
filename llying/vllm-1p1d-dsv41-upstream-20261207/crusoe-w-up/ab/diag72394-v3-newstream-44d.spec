# E8 pair 1 (12-14 23:42): diag72394-v3-44d.spec + LYL_DIAG_COMM_STREAM=new: the comm stream is a HIP stream created
# with hipStreamCreateWithFlags (non-blocking), outside PyTorch's stream pool.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-v3-44d.spec
PR_ENV+=(LYL_DIAG_COMM_STREAM=new)
