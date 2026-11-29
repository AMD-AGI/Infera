. /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/holder/snap.sh
bash docker/build.sh series-C1.txt infera-vllm:nightly-de7cf7f8-C1 > /dev/null 2>&1 || exit 1
# C1 at C136 again (first try: VRAM of the previous run not yet freed)
bash holder/item_seq.sh "C1|scan-C1-c136|CONC=136"
