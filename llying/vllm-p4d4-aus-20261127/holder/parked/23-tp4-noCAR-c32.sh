. /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/holder/snap.sh
bash docker/build.sh series-C1.txt infera-vllm:nightly-de7cf7f8-C1 > /dev/null 2>&1 || exit 1
# decode TP4 at C32 again, with --disable-custom-all-reduce (first TP4 full run: GPU Hang after ~30 min)
bash holder/item_seq.sh "F-B0|sw-tp4-noCAR-c32|CONC=32 D_PARALLEL=tp4 DECODE_REQUEST_WEIGHT=125000 D_ARGS_X=--disable-custom-all-reduce"
