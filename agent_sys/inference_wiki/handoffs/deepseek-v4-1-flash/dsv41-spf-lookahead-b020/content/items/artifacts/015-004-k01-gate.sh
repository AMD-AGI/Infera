# k01 = c30 + SPF with UMBP lookahead: comes up, passes the gate, p_spf patched with lookahead.
source ${WIKI_PATH_003}
ARM=arms/k01-pspf-la.sh GATE=1 STOP_AFTER_GATE=1 EST_MIN=60
export ARM GATE STOP_AFTER_GATE
# rc=0 node=node-002 job=<allocation> run=cr-004-k01-gate-1202T0938 start=2026-12-02T09:38:08Z min=8
