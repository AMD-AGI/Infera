# FORMAL k39 @ c1152 on v3-160: c1216 (H/020 815,107) is below c1152 (F/060 827,487, same node) -> peak at c1152; H/010 was a
# slow first round. This is the clean same-node head for the formal checks of k42 (P 48k) / k43 (D overlap) at c1152.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-160 job=385676 run=cr-H-030-k39-c1152-formal-rep-1205T1020 start=2026-12-05T10:20:11Z min=118
