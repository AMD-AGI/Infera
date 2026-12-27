# n25f-fcfs (12-26, user 05:15) = n25f without shortest-prefill-first (#72396) and the UMBP lookup prefetch (#72397): prefill on
# vLLM's default fcfs policy, lookup_prefetch_limit back to its default 0. leg.sh appends P_ARGS_X last (a repeated flag overrides the
# recipe's) and UMBP_EXTRA_JSON after its own "lookup_prefetch_limit":8 (the last duplicate key wins in json.loads).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/arms/n25f.sh
P_ARGS_X+=(--scheduling-policy fcfs)
UMBP_EXTRA_JSON='"lookup_prefetch_limit":0'
