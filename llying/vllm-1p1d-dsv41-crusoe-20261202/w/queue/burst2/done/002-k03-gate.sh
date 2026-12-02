# k03 = c30 + UMBP touch_gpu_hits: gate + MORI batch_touch probe ("[umbp_touch] ... batch_touch=").
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k03-umbptouch.sh GATE=1 STOP_AFTER_GATE=1 EST_MIN=40
export ARM GATE STOP_AFTER_GATE
# rc=0 node=crsuse2-m2m-v3-117 job=377454 run=cr-burst2-002-k03-gate-1202T1003 start=2026-12-02T10:03:19Z min=8
