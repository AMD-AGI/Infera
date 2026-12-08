# k97 (12-08, crusoe, diagnostic only, never scored) = k50 (current best) with the k95 profiling setup on BOTH legs:
# decode keeps rocprofiler registered on the classic HIP graph executor (same-node reference for the k96 / k60 DEP2
# decode kernel breakdown); prefill (eager) keeps rocprofiler registered too, for a fresh P step breakdown on k50
# (the last one is k95 on k39, 12-04).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k50-k45-plpt8k.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == ROCPROFILER_REGISTER_ENABLED=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
_p=(); for _e in "${P_ENV_X[@]}"; do [[ $_e == ROCPROFILER_REGISTER_ENABLED=* ]] || _p+=("$_e"); done; P_ENV_X=("${_p[@]}")
D_ENV_X+=(DEBUG_HIP_GRAPH_CLASSIC_PATH=1)
