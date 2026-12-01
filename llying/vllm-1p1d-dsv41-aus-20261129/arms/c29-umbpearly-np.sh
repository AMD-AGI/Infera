# c29 (12-01, AUS) = c22 + UMBP early async loads while the batch is full (instr/umbp_early_load.py, vllm#65597 core;
# analysis/backports.zh-CN.md, host-kv-tier-vs-hicache.zh-CN.md option 2). Same module as c25, on the c22 base.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c22-noprof-pd.sh
[[ " ${EXTRA_INSTR:-} " == *" umbp_early_load "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} umbp_early_load"
P_ENV_X+=(VPD_UMBP_EARLY=1)
P_ARGS_X+=(--max-num-inflight-kv-loads "${UMBP_INFLIGHT:-4}")
