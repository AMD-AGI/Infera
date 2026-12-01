# c28 (12-01, AUS) = c22 (rocprofiler off on P and D) + prefill shortest-prefill-first admission reading UMBP hits
# (instr/p_spf.py, vllm#66705 rewritten for UMBP; analysis/backports.zh-CN.md). Same module as c23, on the c22 base.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c22-noprof-pd.sh
[[ " ${EXTRA_INSTR:-} " == *" p_spf "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} p_spf"
P_ENV_X+=(VPD_P_SPF=1)
