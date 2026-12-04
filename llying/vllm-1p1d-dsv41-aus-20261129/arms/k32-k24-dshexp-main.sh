# k32 (12-04, crusoe) = k24 with the decode shared experts on the main stream (VLLM_DISABLE_SHARED_EXPERTS_STREAM=1, no aux-stream
# overlap). Brackets d-step-breakdown #2 together with k31: the k93 trace shows the aux-stream shared expert (3.3 ms of kernels)
# hides all but 0.9 ms but stretches the router by ~1.5 ms per step; serialising costs the 3.3 ms but frees the router ->
# expected net ~+1 ms (worse) unless the classic-executor trace overstated the overlap. Bit-exact. Judge: steplog-d intercept
# vs E/150 (k24, same node).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k24-k23-k2.sh
D_ENV_X+=(VLLM_DISABLE_SHARED_EXPERTS_STREAM=1)
