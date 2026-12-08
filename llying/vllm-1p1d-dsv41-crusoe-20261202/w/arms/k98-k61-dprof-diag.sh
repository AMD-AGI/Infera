# k98 (12-08, crusoe, diagnostic only, never scored) = k61 (DEP2 + aiter a4w4 fused_moe + MoRI) with the k93 decode
# profiling setup (rocprofiler registered on D, classic HIP graph executor), for its decode kernel breakdown vs k96 / k97.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k61-k60-a4w4ep.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == ROCPROFILER_REGISTER_ENABLED=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
