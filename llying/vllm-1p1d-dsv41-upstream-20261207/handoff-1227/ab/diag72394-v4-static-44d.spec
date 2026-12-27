# E11 pair 1 (12-15 01:06): diag72394-v4-44d.spec + DEBUG_HIP_DYNAMIC_QUEUES=0: a stream keeps the HW queue it got when
# it was created (the default 1 lets an idle stream give its queue back and pick one again on its next launch).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-v4-44d.spec
PR_ENV+=(DEBUG_HIP_DYNAMIC_QUEUES=0)
