# c1 (11-29, AUS) = b5 + decode runs each MoE layer's shared expert on vLLM's aux stream (high priority), overlapped
# with the routed experts' all-gather / GEMM / reduce-scatter, as prefill already does (b2). Decode steps carry
# ~1.5k tokens (≈257 requests × 6), above the default 256-token threshold, so the shared expert runs serially today.
# Needs AUX_PRIO=1 (mounts instr/aux_prio.py in both legs). Run with SESSION_AFFINITY=off (b5).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/b5.sh
D_ENV_X+=(VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=65536 AUX_STREAM_PRIORITY=1)
