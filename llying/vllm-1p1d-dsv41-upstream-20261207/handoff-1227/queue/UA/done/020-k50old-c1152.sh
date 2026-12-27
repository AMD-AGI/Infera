# FORMAL k50 @ c1152 on the old stack (crusoe's own best P2D2 recipe, entries M/030 and Q/020 earlier: 837,729 -
# 863,378), right after 010-u16 on the same node: the strict same-node pair for the 860k alignment.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k50-k45-plpt8k.sh CONC=1152 GATE=1 EST_MIN=200; export ARM CONC GATE EST_MIN
# w-up queue (12-14): run it with w/'s own pipeline, env.sh (kit = w/kit, old image 054985cc1e03-nightly-9c1d45c2, loaded
# from its tar when missing), arms and instr. Logs and the summary line go to w/logs; a copy of w/'s pipeline and env.sh
# goes to this run's w-up snapshot dir.
entry_main() {
    mkdir -p "$snap/w" && cp /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/pipeline_cr.sh /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/env.sh "$snap/w/"
    ( cd /shared_nfs/liyingli/vllm-pd-dpsk/w && bash scripts/pipeline_cr.sh )
}
# rc=0 node=crsuse2-m2m-v3-183 job=419782 run=cr-UA-020-k50old-c1152-1214T0835 start=2026-12-14T08:35:01Z min=132
