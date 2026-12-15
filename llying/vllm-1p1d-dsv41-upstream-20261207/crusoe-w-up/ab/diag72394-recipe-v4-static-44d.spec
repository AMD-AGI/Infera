# E13 pair 2 (12-15 01:41; was planned as pair 1): diag72394-recipe-v4-44d.spec + DEBUG_HIP_DYNAMIC_QUEUES=0. In cr-E11 pair 2 (default dynamic
# queues) the split's RCCL kernels and the expert kernels were on the same HW queue in every snapshot.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-recipe-v4-44d.spec
PR_ENV+=(DEBUG_HIP_DYNAMIC_QUEUES=0)
