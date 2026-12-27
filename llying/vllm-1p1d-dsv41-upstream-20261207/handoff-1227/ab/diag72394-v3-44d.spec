# #72394 alone with diagnostic copy v3 (12-14 23:42, experiments E7 / E8): as diag72394-44d.spec, but split_ag_rs.py is
# overlay/diag-72394-v3 (v2 + stream handles and thread in the logs, a log of split calls with unequal per-rank sizes,
# switches LYL_DIAG_SPLIT_EQUAL_ONLY / LYL_DIAG_COMM_STREAM, off here).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-44d.spec
PR_EXTRA=("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/diag-72394-v3/split_ag_rs.py|/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/split_ag_rs.py|-")
