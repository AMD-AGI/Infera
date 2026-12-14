# Fused Q RoPE rerun (12-14 18:30, experiment E1 pair 2). The first ABA (cr-UB1-080-aba-rope-72389) did not exercise the
# fused path: it runs only on steps without decode tokens, and nearly every step of the prefill workload (16k in /
# 32 out, 32 concurrent) carries decoding requests; its drift (A2 vs A1 +3.9%) also exceeded the effect. This run adds
# the prefill1 workload (16k in / 1 out: decode-free steps, as on the 1P1D prefill instance) and the recipe prefill's
# --long-prefill-token-threshold 8192 (both configurations). A / B as prrope-aba-44d.spec (vLLM 8f663b8dbd + aiter
# cee731e16, MIN_TOKENS 2048).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/prrope-aba-44d.spec
ARGS_X=(--long-prefill-token-threshold 8192)
