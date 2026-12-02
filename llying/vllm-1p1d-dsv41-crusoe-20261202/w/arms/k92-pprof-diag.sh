# k92 (12-02, crusoe, diagnostic only, never scored) = c30 with rocprofiler-sdk left registered in PREFILL (drops c22's
# P ROCPROFILER_REGISTER_ENABLED=0) so the torch profiler records GPU kernels. Used with STOP_AFTER_SMOKE=1
# PROFILE_SMOKE=1 PROFILE_AT=1: profile 8 fresh ~16k-token prompts, then read _engram_lookup_kernel time per call
# (healthy AUS node 4.5 ms; fragmented-memory first runs 15-69 ms). crusoe A / B baselines: P full step 324 / 335 ms at
# 0.5 Mtok vs AUS e06b 259.8.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/c30-dmnbt-np.sh
_p=(); for _e in "${P_ENV_X[@]}"; do [[ $_e == ROCPROFILER_REGISTER_ENABLED=* ]] || _p+=("$_e"); done; P_ENV_X=("${_p[@]}")
