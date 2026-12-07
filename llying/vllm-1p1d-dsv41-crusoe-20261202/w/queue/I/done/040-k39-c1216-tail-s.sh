# Screen: k39 @ c1216 tail baseline on the I node (drift check for I/020-I/030); replace with a ready candidate if any.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1216 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-208 job=385677 run=cr-I-040-k39-c1216-tail-s-1205T1652 start=2026-12-05T16:52:07Z min=100
