# End-to-end AgentX path check (trace cache, harness, golden restart) with a short FAST run at c256; not a result.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
CONC=256 FAST=1 DURATION=600 EST_MIN=75
export CONC FAST DURATION
