# k39 (12-04, crusoe) = k38 (decode a4w4 experts + fp4 dispatch + a4w4 table) + k27's prefill change (max-num-batched-tokens
# 32768 + prefill GMU 0.93, P time per token -15% in E/130). With decode ~6-8% faster, P (97% busy at c960, queue 25-40)
# becomes the next limit at higher concurrency. Needs DMOE_A4_TAG (see k38). GATE forced by k38.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k38-k24-da4w4.sh
P_ARGS_X+=(--max-num-batched-tokens 32768)
export PREFILL_GMU=0.93
