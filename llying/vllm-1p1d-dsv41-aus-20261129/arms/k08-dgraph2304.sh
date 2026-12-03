# k08 (12-02, crusoe) = c30 + decode FULL cudagraph capture up to 2304 tokens (was 1728, r1-capacity). With k=4 every
# decode request is 5 tokens, so 1728 covers <= 345 running requests per rank; at c928 decode runs ~270-350 per rank and
# 42% (v3-059) / 75% (v3-018) of decode steps had no FULL graph descriptor (eager, slower; some are mixed steps with new
# requests that never use the graph). 2304 tokens covers 460 requests. Cost: a few more captured graphs (~+1 GiB decode
# memory -> KV -1%; k06 showed decode KV does not bind at c928). Expect: fewer steps without a FULL graph, lower decode
# step time at high running counts -> throughput at c928. Check decode.log "Graph capturing finished ... took X GiB" and
# the steplog share of steps without a FULL graph descriptor.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c30-dmnbt-np.sh
D_ARGS_X+=(--max-cudagraph-capture-size 2304)
