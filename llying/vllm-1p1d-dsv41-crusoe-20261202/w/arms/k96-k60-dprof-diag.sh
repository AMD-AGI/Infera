# k96 (12-08, crusoe, diagnostic only, never scored) = k60 (D DEP2 on image 8a13616) with rocprofiler-sdk left registered
# in DECODE + classic HIP graph executor (as k93), so the torch profiler records the decode GPU kernels. Goal: where the
# DEP2 decode step loses ~16 ms vs k45 at equal reqs/rank (72.2 vs 56.3 ms @ 250-299 reqs/rank, K/040 vs K/050, x 1.28):
# MoE (mega_moe + MoRI dispatch / combine) vs the rest -> fixable or structural, and the DEP4 extrapolation.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k60-dep2-8a13616.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == ROCPROFILER_REGISTER_ENABLED=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
D_ENV_X+=(DEBUG_HIP_GRAPH_CLASSIC_PATH=1)
