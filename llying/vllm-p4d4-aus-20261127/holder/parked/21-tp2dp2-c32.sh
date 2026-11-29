. /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/holder/snap.sh
bash docker/build.sh series-C1.txt infera-vllm:nightly-de7cf7f8-C1 > /dev/null 2>&1 || exit 1
# 3b step 1: decode TP2xDP2 at C32 (draft 4)
bash holder/item_seq.sh "F-B0|sw-tp2dp2-c32|CONC=32 D_PARALLEL=tp2dp2 DECODE_REQUEST_WEIGHT=125000"
