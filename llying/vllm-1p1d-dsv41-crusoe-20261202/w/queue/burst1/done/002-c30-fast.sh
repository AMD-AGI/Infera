# End-to-end AgentX path check (trace cache, harness, golden restart) with a short FAST run at c256; not a result.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
CONC=256 FAST=1 DURATION=600 EST_MIN=75
export CONC FAST DURATION
# rc=0 node=crsuse2-m2m-v3-117 job=377293 run=cr-002-c30-fast-1202T0850 start=2026-12-02T08:50:16Z min=39
