# Bring-up on crusoe: c30 + UMBP 800 GB, smoke + gsm8k / needle + kv-aware gate only (no AgentX).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
GATE=1 STOP_AFTER_GATE=1 EST_MIN=60
export GATE STOP_AFTER_GATE
# rc=0 node=crsuse2-m2m-v3-117 job=377293 run=cr-001-c30-gate-1202T0839 start=2026-12-02T08:39:46Z min=9
