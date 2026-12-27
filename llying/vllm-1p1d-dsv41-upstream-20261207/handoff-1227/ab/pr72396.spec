# pr_ab spec: #72396 (shortest-prefill-first scheduling policy), on the latest ROCm nightly (its test file conflicts with
# main; only the vllm/ files are mounted here). main = the image (fcfs); pr = main + the PR's files with
# --scheduling-policy shortest_prefill_first. The policy reorders waiting / running prefills: the mixed workload
# (prompts of 8192 +-90% tokens queueing together) shows its effect on TTFT; decode and GSM8K check for regressions.
IMG=vllm/vllm-openai-rocm:nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409
OVL=/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/pr72396-main
PR_FILES=(config/scheduler.py engine/arg_utils.py v1/core/sched/request_queue.py v1/core/sched/scheduler.py
          v1/core/sched/shortest_prefill_first.py)
PR_ARGS=(--scheduling-policy shortest_prefill_first)
WORKLOADS="mixed decode gsm8k"
