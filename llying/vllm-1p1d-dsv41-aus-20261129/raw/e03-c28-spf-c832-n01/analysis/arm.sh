# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c28-pspf-np.sh
# c28 (12-01, AUS) = c22 (rocprofiler off on P and D) + prefill shortest-prefill-first admission reading UMBP hits
# (instr/p_spf.py, vllm#66705 rewritten for UMBP; analysis/backports.zh-CN.md). Same module as c23, on the c22 base.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c22-noprof-pd.sh
[[ " ${EXTRA_INSTR:-} " == *" p_spf "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} p_spf"
P_ENV_X+=(VPD_P_SPF=1)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/e03-c28-spf-c832-n01/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/e03-c28-spf-c832-n01/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
