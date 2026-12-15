# E12 pair 1 (12-15 01:41): the image as shipped + DEBUG_HIP_DYNAMIC_QUEUES=0 (every stream keeps the HW queue it got at
# creation). Baseline for diag72394-v4-static-44d.spec (cr-E11 pair 1): how much of its 130k tok/s on prefill1 is the
# runtime setting alone.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/aaa-44d.spec
PR_ENV=(DEBUG_HIP_DYNAMIC_QUEUES=0)
