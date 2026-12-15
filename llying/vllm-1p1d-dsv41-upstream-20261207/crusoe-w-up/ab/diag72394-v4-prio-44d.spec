# E9 pair 1 (12-15 01:06): diag72394-v4-44d.spec + a high-priority comm stream that the HIP runtime really treats as
# high priority. This image's runtime ignores stream priorities by default (probe logs/probe/hip_queue_probe-v3-200-
# 1215T0102.log: a priority -1 stream is counted under "normal" and shares the 4 normal queues), so
# DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 is set for the whole server: every stream created with a priority gets queues
# from that priority's own pool.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-v4-44d.spec
PR_ENV+=(LYL_DIAG_COMM_STREAM=high DEBUG_HIP_IGNORE_STREAM_PRIORITY=0)
