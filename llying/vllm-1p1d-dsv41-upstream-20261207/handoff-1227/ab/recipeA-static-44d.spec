# E13 pair 1 (12-15 01:41; was planned as E12 pair 2): the recipe's prefill setting without #72394 (configuration A of diag72394-recipe-44d.spec:
# image + mix/a-72385-72388, MXFP4 dispatch + FP8 combine, --long-prefill-token-threshold 8192) run as phase b, +
# DEBUG_HIP_DYNAMIC_QUEUES=0. Baseline for diag72394-recipe-v4-static-44d.spec.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-recipe-44d.spec
OVL=$A_OVL
PR_FILES=("${A_FILES[@]}")
PR_EXTRA=()
PR_ENV=("${A_ENV[@]}" DEBUG_HIP_DYNAMIC_QUEUES=0)
