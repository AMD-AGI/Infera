# c32 (12-01, AUS) = c30 + DSV4 routed top-k as vLLM's single-launch Triton dsv4_topk on gfx950 in the decode leg
# (instr/d_topk_single.py, vllm#65742 merged 11-25, Python only; analysis/decode-kernel-backports.zh-CN.md #1).
# Replaces the HIP topkGatingSoftplusSqrt<6,384> on every non-hash 384-expert MoE layer under AITER MoE (d04: 21.9 us x
# 40 calls = 0.88 ms per ~82 ms step); PR microbench 3.2-7.9 us per call -> expect ~0.6-0.7 ms/step (~0.8%).
# Numerics: ids identical except near-ties (2 fp32 ulp), weights within 1.2e-7 -> GATE=1 for the first run.
# Before: scripts/decode_backport_test.sh t1 d_topk_single_test.py (PASS). Check decode.log for "[d_topk_single] patched"
# (both modules, every rank) and "dsv4_topk on (...) rows"; compare the D step fit (steplog-d) with e06b (20.1 + 0.237).
# Prefill unchanged (the env var only goes to the decode leg).
PARENT=${PARENT:-/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c30-dmnbt-np.sh}
source "$PARENT"
[[ " ${EXTRA_INSTR:-} " == *" d_topk_single "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_topk_single"
D_ENV_X+=(VPD_D_TOPK1=1)
