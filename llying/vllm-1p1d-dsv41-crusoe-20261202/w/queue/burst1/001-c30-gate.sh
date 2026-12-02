# Bring-up on crusoe: c30 + UMBP 800 GB, smoke + gsm8k / needle + kv-aware gate only (no AgentX).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
GATE=1 STOP_AFTER_GATE=1 EST_MIN=60
export GATE STOP_AFTER_GATE
