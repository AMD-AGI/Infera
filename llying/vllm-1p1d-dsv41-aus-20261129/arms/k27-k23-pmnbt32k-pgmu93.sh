# k27 (12-03, crusoe) = k23 + prefill --max-num-batched-tokens 16384 -> 32768 (= k14's change) + prefill GMU 0.95 -> 0.93.
# Why again: k14 (E/050, k10 base) ran ~70 min of AgentX before a prefill HSA_STATUS_ERROR_OUT_OF_RESOURCES; its steplog-p
# shows full 32k steps at 470 ms vs 271 ms for 16k steps on k10 (E/030, same node, ctx_sum 0.39M vs 0.34M) -> ~13% less P
# time per token. P steps also carry a large per-step cost: on k23 (E/080) steps whose larger rank has < 2k tokens still
# take ~160-170 ms vs 254 ms for full 16k steps.
# Why k14 died: at 32k vLLM's profile counts +5.7 GiB non-torch and +5.3 GiB peak activation (176.12 / 10.62 GiB vs
# k23's 170.45 / 5.28), yet device free after the KV allocation was only 0.6 GiB (k23: 4.4 GiB) -> no room for ROCr
# scratch / allocator growth. GMU 0.93 hands back 5.8 GiB: free ~6.4 GiB at start; P KV ~81 GiB (k23 97.7; P KV is the
# local prefix cache, UMBP behind it).
# Expect: P full-step time per token -10..-13%, P queue / TTFT down; end to end within noise at c960 (decode-bound) unless
# P queueing limits it -> the value is headroom for a higher concurrency on k23. Check: steplog-p M lines free >= ~4 GiB
# for the whole run, P cache hit (local vs UMBP) not down by more than a few points.
# Fail: OOM again -> drop (a further GMU cut costs prefix cache).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k23-k11-dmns512-cushion.sh
P_ARGS_X+=(--max-num-batched-tokens 32768)
export PREFILL_GMU=0.93
