# E10 pair 2 (12-15 01:06): diag72394-v4-44d.spec + LYL_DIAG_COMM_STREAM=cumask: the comm stream is created with
# hipExtStreamCreateWithCUMask (all CUs), which always gets its own HW queue outside the shared pool (probe
# logs/probe/hip_queue_probe-v3-200-1215T0102.log). On 12-11 / 12-12 (other cluster) this kind of comm stream made the
# split about 20% slower than a pool stream.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-v4-44d.spec
PR_ENV+=(LYL_DIAG_COMM_STREAM=cumask)
