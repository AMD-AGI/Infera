# k01 = c30 + SPF with UMBP lookahead: comes up, passes the gate, p_spf patched with lookahead.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k01-pspf-la.sh GATE=1 STOP_AFTER_GATE=1 EST_MIN=60
export ARM GATE STOP_AFTER_GATE
# rc=0 node=crsuse2-m2m-v3-117 job=377293 run=cr-004-k01-gate-1202T0938 start=2026-12-02T09:38:08Z min=8
