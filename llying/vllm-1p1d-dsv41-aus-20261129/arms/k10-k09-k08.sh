# k10 (12-03, crusoe) = k09 (k05: P k01 SPF + lookahead, k02 fused Q RoPE; k07: D c32 top-k, c33 FlyDSL sparse MLA) + k08
# (decode FULL cudagraph capture 2304 tokens). k08 screening (v3-018 c928): non-graph decode steps 75% -> 0%, mean decode
# step 105.7 -> 97.8 ms at ~340-350 requests, steady window +4.4%, interactivity +9%; graph memory +1.26 GiB (KV -1.3%).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k09-k05-k07.sh
D_ARGS_X+=(--max-cudagraph-capture-size 2304)
