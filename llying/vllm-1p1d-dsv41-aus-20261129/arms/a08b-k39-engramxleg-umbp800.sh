# a08b (12-06, AUS) = a08 with UMBP 800 GB (g03's pool): isolates the cost of one shared Engram copy (decode reads it
# from the prefill socket; prefill's own lookups unchanged) from the pool-size gain. Compare with a05 (g03) at c1152:
# throughput, D ITL / TPOT, P full-step time; card1 GTT should drop by ~189 GiB (1,134 -> ~945).
A08_UMBP_GB=800
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/a08-k39-engramxleg.sh
