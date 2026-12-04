# k23 (12-03, crusoe) = k11 + decode --max-num-seqs 512 (= k18) + a 6 GiB pre-reserved allocator block on decode
# (instr/d_alloc_cushion.py) + decode GMU 0.95 -> 0.945. Analysis: opt/llying/vllm-1p1d-dsv41-aus-20261129/analysis/
# d-runtime-memory-growth.zh-CN.md. k18/k20 did not die from the indexer workspace (it is locked; steps at the crash are
# pure 4-token decode, no preemption, no Resized-workspace): vLLM's post-capture sampler warm-up caches blocks for
# min(S, T) rows (gpu_worker.py:1237-1252) -> k11 (S=1024) keeps ~6.0 GiB of cached free blocks, S=512 only 3.2-4.5 GiB.
# The verify step samples reqs x (k+1) rows (~2.7 MB/row of eager logits/sampler blocks); once the AgentX ramp passes
# ~1,100-1,700 rows per rank the allocator maps a new larger segment at each new row maximum (reserved +8-12 GiB in ~20 s,
# allocated flat) until free = 0 MB and ROCr cannot allocate scratch for an RCCL ncclDevKernel_Generic_1 launch
# (HSA_STATUS_ERROR_OUT_OF_RESOURCES). The cushion restores k11's behaviour: one 6 GiB free block (>= ~5.4 GiB at the
# 2,048-row maximum of S=512, k=3) that every larger transient is split from. GMU -0.005 (-1.44 GiB KV) keeps ~3.7 GiB
# device free after the cushion (k11 ran at 4.6, k15 survived at 2.4).
# Expect: "Available KV cache memory" ~104.8 GiB (k11 95.91, k18 106.22) -> ~68.5M tokens/rank (+9% vs k11 62.7M);
# "[d_alloc_cushion] ... cushion 6.00 GiB" on both ranks; steplog-d M lines: reserved flat for the whole run
# (start ~ k18's 270.4 - 1.44 + 6 = ~275 GiB), free >= ~3 GiB, host-telemetry decode vram flat. Running per rank < 512.
# Fail signal: reserved still climbing after the first ~2 min of the AgentX ramp -> stop, keep k11.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k11-k10-k3.sh
D_ARGS_X+=(--max-num-seqs 512)
export DECODE_GMU=0.945
[[ " ${EXTRA_INSTR:-} " == *" d_alloc_cushion "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} d_alloc_cushion"
D_ENV_X+=(VPD_D_CUSHION_GIB=6 VPD_D_CUSHION_MIN_FREE_GIB=2)
