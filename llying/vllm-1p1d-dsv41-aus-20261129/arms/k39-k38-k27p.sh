# k39 (AUS port, 12-05) = k38 (k24 + decode a4w4 MoE with MXFP4 all-gather passthrough) + k27's prefill side (prefill
# --max-num-batched-tokens 32768, prefill GMU 0.93). Rebuilt on AUS from crusoe's LOG (k39 = k38 + k27, 12-04; the crusoe
# k39 arm file was not pushed): crusoe formal k39 c960 775,329, c1024 799,605, c1152 827,487 (v3-059).
# Decode table: tune/dmoe/a4map4096to2048s generated on AUS (make_dmoe_csv --act fp4 --map 4096=2048,512=256,8=2).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k38-k24-da4w4.sh
P_ARGS_X+=(--max-num-batched-tokens 32768)
export PREFILL_GMU=0.93
