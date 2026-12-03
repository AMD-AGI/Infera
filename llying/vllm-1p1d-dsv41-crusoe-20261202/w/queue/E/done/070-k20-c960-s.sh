# Screen: k20 (k11 + decode max-num-seqs 512 + max-num-batched-tokens 2048 + graph cap 2048) @ c960. k18 (k11 + k15) lost
# decode to hipErrorLaunchOutOfResources at minute 45-47 of the warmup at c960 (E/060) and c992 (A/160, twice). k20 sizes
# the decode token budget to the indexer workspace rows. Pass = the whole run without OOM; compare throughput / decode KV
# with A/150-type k11 numbers (no k11 @ c960 round on this node; E/030 k10 @ c960 is the node reference).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k20-k11-dmns512-t2048.sh CONC=960; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-070-k20-c960-s-1203T1421 start=2026-12-03T14:21:42Z min=105
