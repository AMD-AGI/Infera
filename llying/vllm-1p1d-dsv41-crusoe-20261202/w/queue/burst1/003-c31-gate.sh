# c31 = c30 + UMBP lazy offload: does it come up and pass the gate (smoke + gsm8k / needle + kv-aware)?
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/c31-lazy-np.sh GATE=1 STOP_AFTER_GATE=1 EST_MIN=60
export ARM GATE STOP_AFTER_GATE
