# k93 (12-04, crusoe, diagnostic only, never scored) = k24 with rocprofiler-sdk left registered in DECODE (drops
# ROCPROFILER_REGISTER_ENABLED=0 on D) so the torch profiler records decode GPU kernels under the production AgentX load,
# on the classic HIP graph executor (DEBUG_HIP_GRAPH_CLASSIC_PATH=1: rocprofiler + segmented executor = the decode deadlock
# root cause, analysis/decode-deadlock). Goal: a decode step breakdown for k24 (k=2, ~300-360 reqs/rank) like
# analysis/p-step-breakdown -- which kernels make the 20-38 ms intercept and the 0.14-0.15 ms/req slope -> next D candidates.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k24-k23-k2.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == ROCPROFILER_REGISTER_ENABLED=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
D_ENV_X+=(DEBUG_HIP_GRAPH_CLASSIC_PATH=1)
