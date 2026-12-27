# E10 pair 1 (12-15 01:06): diag72394-v4-44d.spec + GPU_MAX_HW_QUEUES=16: 16 HW queues per priority instead of 4, so
# the runtime, which takes an unshared queue before sharing one, rarely has to put two active streams on one queue.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-v4-44d.spec
PR_ENV+=(GPU_MAX_HW_QUEUES=16)
