# E11 pair 2 (12-15 01:06): #72394 in the recipe's prefill setting with diagnostic copy v4 (as diag72394-recipe-44d.spec,
# split_ag_rs.py = overlay/diag-72394-v4) and a queue snapshot every 2048 split calls: in cr-E2 / cr-E5 this setting lost
# the gain from its second workload on.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-recipe-44d.spec
PR_EXTRA=("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/diag-72394-v4/split_ag_rs.py|/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/split_ag_rs.py|-")
PR_ENV+=(LYL_DIAG_QSNAP_EVERY=2048)
