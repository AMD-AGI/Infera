. /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/holder/snap.sh
bash docker/build.sh series-C2.txt infera-vllm:nightly-de7cf7f8-C2 > /dev/null 2>&1 || exit 1
# vLLM mix TP4 C8
bash holder/item_seq.sh "mix-tp4|mx-c8|CONC=8 STEPS=score"
