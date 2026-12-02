# Diagnostic (12-02): which KFD userptr (pinned / registered host memory) is left in the c30 engine processes on crusoe?
# B's baseline on v3-221 lost 6-7.5% of the scored window per engine worker to KFD queue evictions (longest 21-27 s) under a
# co-tenant's compaction storm. HOSTALLOC_LOG=1 logs every hipHostMalloc / hipHostRegister / torch pinned allocation per
# process (replaces decode's abrt shim for this run). Bring-up + smoke only.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
HOSTALLOC_LOG=1 STOP_AFTER_SMOKE=1 EST_MIN=30
export HOSTALLOC_LOG STOP_AFTER_SMOKE
