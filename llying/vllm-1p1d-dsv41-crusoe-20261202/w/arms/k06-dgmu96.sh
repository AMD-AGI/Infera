# k06 (12-02, crusoe) = c30 + decode GMU 0.95 -> 0.96: vLLM's CUDA-graph memory estimate makes 0.95 effectively 0.93
# (k90); with --max-num-batched-tokens 4096 decode's peak activation is 6.1-6.5 GiB, so ~11.5 GiB stays outside the budget
# at 0.96 (b06's 0.97 ran out of runtime headroom after ~70 min with the 16k batch). Expect D KV +~2.9 GiB (+3%) -> matters
# only where D KV binds (c928+). Watch decode.log for HSA_STATUS_ERROR_OUT_OF_RESOURCES / OOM over the whole run.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/c30-dmnbt-np.sh
export DECODE_GMU=0.96
