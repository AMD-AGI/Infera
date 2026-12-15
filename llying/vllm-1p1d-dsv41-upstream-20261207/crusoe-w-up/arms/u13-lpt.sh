# u13 (12-12) = u12 + prefill --long-prefill-token-threshold 8192, the k50 step of the crusoe recipe (k50 = k45 + this flag;
# crusoe same-node +1.2% / +1.7% over k45). A vLLM option, no PR. Run on the image with the split comm stream fix
# (infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1).
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/arms/u12-full.sh
P_ARGS_X+=(--long-prefill-token-threshold 8192)
