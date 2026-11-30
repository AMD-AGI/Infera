. /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/holder/snap.sh
bash docker/build.sh series-C2.txt infera-vllm:nightly-de7cf7f8-C2 > /dev/null 2>&1 || exit 1
# P4D4 C2 image, decode DP4, C8, W=1M
bash holder/item_seq.sh "C2|sw-dp4-c8|CONC=8 STEPS=score DECODE_REQUEST_WEIGHT=1000000"
