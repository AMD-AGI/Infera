# k28 (12-03, crusoe) = k23 + prefill --max-num-batched-tokens 24576 + prefill GMU 0.94: the middle point / fallback of k27
# (32k steps + GMU 0.93). k14 (32k) showed ~13% less P time per token than 16k steps; k28 keeps half of the extra activation
# (+~2.7 GiB peak, +~2.9 GiB non-torch by linear scaling of k14's profile) and gives back 2.9 GiB of P KV, so device free
# at start should stay ~4.4 GiB like k23. MoE chunk rows at 24k x 2 ranks / 3 chunks = 16,384 -> still aiter's 16384 bucket.
# Judge as k27: steplog-p per-token full-step time, P free memory (M lines), P queue / TTFT, cache sources.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k23-k11-dmns512-cushion.sh
P_ARGS_X+=(--max-num-batched-tokens 24576)
export PREFILL_GMU=0.94
