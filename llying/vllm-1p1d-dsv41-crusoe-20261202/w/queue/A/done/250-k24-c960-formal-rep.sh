# FORMAL (3600 s) k24 @ c960 replicate on v3-059: confirms the crusoe best (A/220 737,652, +0.35% over k23 under 2.8x co-tenant
# evictions) and is the same-node head for the decode candidates from the k93 breakdown. Replace if a decode candidate is ready first.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k24-k23-k2.sh CONC=960 GATE=0 EST_MIN=190; export ARM CONC GATE
# rc=0 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-250-k24-c960-formal-rep-1204T0328 start=2026-12-04T03:28:31Z min=110
