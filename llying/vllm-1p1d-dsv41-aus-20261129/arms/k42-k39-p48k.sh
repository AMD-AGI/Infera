# k42 (12-05, crusoe) = k39 with prefill max-num-batched-tokens 49152 + prefill GMU 0.90 (MoE chunks stay 3 -> ~32.8k rows each).
# analysis/k39-step-breakdown #3: P is ~95% busy at c1152 (needs 65.7k tok/s/rank vs 68.8k capacity); step size cut P time per
# token 16k->24k->32k by -8%/-15% (k28/k27); a 48k step should take another ~4-7%. GMU 0.90 keeps device free >= ~4 GiB
# (32k at 0.93 left ~5 GiB). Expected: TTFT / P queue down, +0.6-1.4% alone, more once decode items land.
# Check: steplog-p per-token full-step time vs k39, P M-lines free >= 4 GiB, P cache hit unchanged. Needs DMOE_A4_TAG.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k39-k38-k27p.sh
P_ARGS_X+=(--max-num-batched-tokens 49152)
export PREFILL_GMU=0.90
