# k97 (12-08, crusoe, diagnostic only, never scored) = k50 (current best) with the k93 decode profiling setup; same-node
# reference for k96 (k60 DEP2) decode kernel breakdown.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k50-k45-plpt8k.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == ROCPROFILER_REGISTER_ENABLED=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
D_ENV_X+=(DEBUG_HIP_GRAPH_CLASSIC_PATH=1)
