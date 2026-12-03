# k18 (12-03, crusoe) = k11 (k10 + DSpark k=3, golden AL 2.90) + k15 (decode --max-num-seqs 512: indexer decode-logits
# workspace sized by max_num_seqs x (k+1) rows; at k=3 rows = min(4096, 512 x 4) = 2048 -> decode KV ~+8-9%).
# k15 on k10 @ c960 (E/040 vs E/030): decode KV p90 0.99 -> 0.91, decode waiting -21%, throughput +0.6% (decode still bound
# by step compute at c960) -> k15 is the KV headroom for pushing concurrency past c960. No numerics change.
# Running per rank must stay < 512 (c1024: max 512 per rank -> re-check before going past c1024).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k11-k10-k3.sh
D_ARGS_X+=(--max-num-seqs 512)
