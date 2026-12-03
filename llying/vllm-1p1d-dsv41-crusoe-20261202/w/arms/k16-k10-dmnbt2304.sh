# k16 (12-03, crusoe) = k10 + decode --max-num-batched-tokens 4096 -> 2304 (= the FULL graph cap; must stay >= 2304 or the
# 458-request graph is clipped, vllm.py:2631). Same mechanism as k15 from the other side: the indexer decode-logits
# workspace rows = min(T, S x (k+1)) = 4096 -> 2304, 18.0 -> 10.1 GiB (-7.9), lane-1 draft prefill reservation and
# T-sized load buffers -0.2 -> ~ -8 GiB non-KV, decode KV ~ +8%. Costs: a step carries at most 460 requests x 5 tokens
# (A/130 max 424 running per rank) and a local recompute chunk shrinks to what the decode batch leaves (~400-500 tokens;
# A/130 had one ~240k-token recompute on rank 1 taking 104 steps of 4096). Prefer k15 if both cannot run; check the
# same log lines as k15 plus steplog-d steps with big_toks > 0.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k10-k09-k08.sh
D_ARGS_X+=(--max-num-batched-tokens 2304)
