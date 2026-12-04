# k95 (12-04, crusoe, diagnostic only, never scored) = k39 with rocprofiler-sdk left registered on BOTH legs so the torch
# profiler records GPU kernels: decode on the classic HIP graph executor (rocprofiler + segmented executor = the decode
# deadlock root cause), prefill eager as in production. For fresh P and D step breakdowns after k38/k39 changed both sides.
# Needs DMOE_A4_TAG (k38).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k39-k38-k27p.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == ROCPROFILER_REGISTER_ENABLED=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
_p=(); for _e in "${P_ENV_X[@]}"; do [[ $_e == ROCPROFILER_REGISTER_ENABLED=* ]] || _p+=("$_e"); done; P_ENV_X=("${_p[@]}")
D_ENV_X+=(DEBUG_HIP_GRAPH_CLASSIC_PATH=1)
