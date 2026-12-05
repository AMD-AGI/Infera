# arm /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k39-k38-k27p.sh
# k39 (AUS port, 12-05) = k38 (k24 + decode a4w4 MoE with MXFP4 all-gather passthrough) + k27's prefill side (prefill
# --max-num-batched-tokens 32768, prefill GMU 0.93). Rebuilt on AUS from crusoe's LOG (k39 = k38 + k27, 12-04; the crusoe
# k39 arm file was not pushed): crusoe formal k39 c960 775,329, c1024 799,605, c1152 827,487 (v3-059).
# Decode table: tune/dmoe/a4map4096to2048s generated on AUS (make_dmoe_csv --act fp4 --map 4096=2048,512=256,8=2).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k38-k24-da4w4.sh
P_ARGS_X+=(--max-num-batched-tokens 32768)
export PREFILL_GMU=0.93

# pipeline11 diagnostics
P_ENV_X+=(AUX_STREAM_PRIORITY=1)
P_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576) D_ENV_X+=(VLLM_UVA_VMM=1 VLLM_UVA_VMM_MIN_BYTES=1048576)
P_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/f05-k39-c1152/steplog-p) D_ENV_X+=(VPD_STEPLOG_DIR=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/logs/f05-k39-c1152/steplog-d VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)
