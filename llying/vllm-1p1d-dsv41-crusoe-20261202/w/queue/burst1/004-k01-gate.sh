# k01 = c30 + SPF with UMBP lookahead: comes up, passes the gate, p_spf patched with lookahead.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k01-pspf-la.sh GATE=1 STOP_AFTER_GATE=1 EST_MIN=60
export ARM GATE STOP_AFTER_GATE
