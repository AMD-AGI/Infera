. /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/holder/snap.sh
bash docker/build.sh series-C1.txt infera-vllm:nightly-de7cf7f8-C1 > /dev/null 2>&1 || exit 1
# Final-config candidate: F-B0 W=125000 (router picks the decode rank), eval + score per kit/README
bash holder/item_seq.sh "F-B0|final-FB0-W125k-full|DECODE_REQUEST_WEIGHT=125000 STEPS=eval,score"
