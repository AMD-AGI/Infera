# #72394 alone with diagnostic copy v4 (12-15 01:06, experiments E9-E11): as diag72394-v3-44d.spec, but split_ag_rs.py is
# overlay/diag-72394-v4 (v3 + LYL_DIAG_COMM_STREAM=cumask + HIP runtime queue snapshots), with a snapshot every 2048
# split calls (LYL_DIAG_QSNAP_EVERY): the runtime log is on while one split layer is submitted, so every dispatch of that
# layer shows its HW queue id and pipe. Other switches off.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-44d.spec
PR_EXTRA=("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/diag-72394-v4/split_ag_rs.py|/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/split_ag_rs.py|-")
PR_ENV+=(LYL_DIAG_QSNAP_EVERY=2048)
