# k25 (12-03, crusoe) = k23 + the prefill leg also routes through vLLM's single-launch Triton dsv4_topk
# (instr/d_topk_single.py, vllm#65742; decode has used it since k07/k09). The module is already mounted on both legs
# (k09 adds d_topk_single to EXTRA_INSTR); only its env gate was decode-only, so this arm adds just VPD_D_TOPK1=1 on P.
# Why: analysis p-step-breakdown.zh-CN.md (k92 P trace): the HIP topkGatingSoftplusSqrt<6,384> takes ~108 us per
# 16k-token full MoE layer (20 per step) + small replay layers, ~2.3 ms per 16,384-token P step.
# Expected: P full step -1 to -2 ms (~0.5-0.8%); small, below the e2e noise, so judge on the P step fit only.
# Numerics: not bit-exact (expert ids differ only on 2-ulp near-ties, weights within 1.2e-7; same as decode). GATE=1.
# Check: prefill.log has "[d_topk_single] patched ..." on both P ranks and "dsv4_topk on (16384, 384) rows";
# steplog-p full-step (toks=16384) fit intercept vs k23 on the same node (k11 c960: 226.7 + 72.6 ms/Mtok).
# Fail signal: P intercept not lower (or higher) -> drop; the Triton kernel is one 1-warp program per row and was only
# timed at decode sizes (<= 4096 rows).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k23-k11-dmns512-cushion.sh
P_ENV_X+=(VPD_D_TOPK1=1)
