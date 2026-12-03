# Screen on the current best config / concurrency: k15 (k10 + decode --max-num-seqs 512: the indexer decode-logits workspace
# is sized by max_num_seqs x (k+1) rows; ~-8 GiB non-KV -> decode KV +~8%) @ c960 vs E/030 (k10 @ c960) on this node.
# Decode KV is the next limit at k10 @ c960 (p90 0.97). Check "Available KV cache memory" ~103 GiB, running never pinned at 512.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k15-k10-dmns512.sh CONC=960; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-040-k15-c960-s-1203T0851 start=2026-12-03T08:51:13Z min=89
