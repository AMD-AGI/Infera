# #72394 alone with diagnostic copy v2 (12-14 21:55, experiment E5 pair 1): as diag72394-44d.spec, but split_ag_rs.py is
# overlay/diag-72394-v2 (v1 + a log every 2048 split calls with the PyTorch caching allocator's counters).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/ab/diag72394-44d.spec
PR_EXTRA=("/shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/diag-72394-v2/split_ag_rs.py|/usr/local/lib/python3.14/dist-packages/vllm/model_executor/layers/fused_moe/split_ag_rs.py|-")
