# FORMAL (3600 s) concurrency push on the best config: k24 (k23 + k=2) @ c1024 on v3-059 vs A/220 (k24 @ c960, 737,652, crusoe best).
# k24's decode fit 20.5 + 0.150 ms x reqs (per output token slope -4% vs k23) favours larger batches; k23's D KV p90 at c992 was 0.917.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k24-k23-k2.sh CONC=1024 GATE=0 EST_MIN=190; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-230-k24-c1024-formal-1204T0017 start=2026-12-04T00:17:57Z min=111
