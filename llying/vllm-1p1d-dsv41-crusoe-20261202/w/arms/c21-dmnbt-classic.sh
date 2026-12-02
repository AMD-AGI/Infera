# c21 (12-01, AUS) = c18 (k=4, classic executor) + decode --max-num-batched-tokens 4096 (as c19, on the classic executor:
# the segmented one deadlocked 4 of 8 rounds incl. d06's redeploy).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/c18-k4-classic.sh
D_ARGS_X+=(--max-num-batched-tokens 4096)
