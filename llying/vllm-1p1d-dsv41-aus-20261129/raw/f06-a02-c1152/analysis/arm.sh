# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/a02-k39-dgraph1536.sh
# a02 (12-05, AUS) = k39 + decode FULL cudagraph capture cap 2304 -> 1536 tokens. With k=2 (k24+) a decode-only step is
# reqs x 3 tokens and --max-num-seqs 512 caps it at 1,536 tokens, so the captured sizes above 1536 (kept from k08, which
# ran k=4 / max-num-seqs 1024) can never be replayed. vLLM 9c1d45c2 subtracts the profiled CUDA graph pool from the KV
# budget (gpu_worker.py:794-855; f05 decode.log: graph pool 4.48 GiB actual), so dropping those sizes should return part
# of it to the decode KV cache (f05: 108.26 GiB / 70.81 M tokens per rank; D KV p90 0.95-0.99 at c1152 = the cap).
# No numerics change. Check: decode.log "Available KV cache memory" (> 108.26 GiB), "CUDA graph pool memory" (< 4.48 GiB),
# steplog-d share of decode steps without a FULL graph descriptor (should stay ~1%).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k39-k38-k27p.sh
D_ARGS_X+=(--max-cudagraph-capture-size 1536)

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/f06-a02-c1152/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/f06-a02-c1152/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
