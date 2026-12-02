# c31 = c30 + UMBP lazy offload: does it come up and pass the gate (smoke + gsm8k / needle + kv-aware)?
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/c31-lazy-np.sh GATE=1 STOP_AFTER_GATE=1 EST_MIN=60
export ARM GATE STOP_AFTER_GATE
# rc=0 node=crsuse2-m2m-v3-117 job=377293 run=cr-003-c31-gate-1202T0929 start=2026-12-02T09:29:37Z min=8
