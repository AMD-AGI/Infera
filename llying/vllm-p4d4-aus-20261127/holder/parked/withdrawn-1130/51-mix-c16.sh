. /perf_apps/liyingli/bench_agentx/vllm-p4d4-aus-20261127/holder/snap.sh
bash docker/build.sh series-C2.txt infera-vllm:nightly-de7cf7f8-C2 > /dev/null 2>&1 || exit 1
# vLLM mix TP4 C16: eval (GSM8K + AL gate, highest concurrency of the mix curve) + score
bash holder/item_seq.sh "mix-tp4|mx-c16|CONC=16 STEPS=eval,score"
