# c23 (12-01, AUS) = c20 + shortest-remaining-prefill-first ordering on the prefill scheduler (instr/p_spf.py, vllm#66705
# backported; analysis/backports.zh-CN.md #2). Running prefill chunks, the KV-holding queue and the first 64 waiting
# requests whose UMBP hit is known are sorted by remaining prefill tokens; unknown requests keep their slots; a known
# request waiting > VPD_P_SPF_MAX_WAIT_S (module default) goes first. Policy stays fcfs, no engine-arg change.
# Without lookahead the waiting side only sorts requests the admission loop already looked up (see c24).
# Compare with c20 on the same node: TTFT mean / p50 / p90 (AgentX), P queue time, P "[p_spf] ... stats" (running /
# holding / waiting reorders, known vs unknown), P tokens per full step (must not drop), tok/s/GPU. GATE=1 not needed
# for numerics (ordering only) but keep GATE=1 for the first run.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c20-dfix.sh
[[ " ${EXTRA_INSTR:-} " == *" p_spf "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} p_spf"
P_ENV_X+=(VPD_P_SPF=1)
