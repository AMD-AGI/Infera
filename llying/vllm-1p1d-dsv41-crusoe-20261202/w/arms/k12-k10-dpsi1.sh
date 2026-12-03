# k12 (12-03, crusoe) = k10 + decode --prefill-schedule-interval 2 -> 1 (D_PSI, r1-capacity; vLLM default 1): admit new
# requests (their KV load / first step) on every decode step instead of every 2nd. D_PSI=2 was chosen when mixed steps ran
# eager; with k08 (graph cap 2304) 100% of decode steps carry a FULL graph (A/100: 65 of 40,049 without) and decode still
# queues ~5 requests per rank at c928 -> admitting every step may keep more requests running. Risk: more mixed steps
# (slower) for the running batch -> interactivity. Compare with A/110 (k10 @ c928 formal) on the same node.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k10-k09-k08.sh
export D_PSI=1
