. /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/holder/snap.sh
bash docker/build.sh series-C2.txt infera-vllm:nightly-de7cf7f8-C2 > /dev/null 2>&1 || exit 1
# A/B: mix TP4 C4 with custom all-reduce ON (GPU-hang risk: parked until decided)
bash holder/item_seq.sh "mix-tp4|mx-c4-car|CONC=4 STEPS=score CAR=1"
