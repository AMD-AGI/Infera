# Screen (filler): k45 @ c1088 on v3-208 -- with decode faster and prefill the limit, the throughput peak may move below c1152;
# compare with I/025 (k43 @ c1216) and H/040 (k43 @ c1152 formal).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k45-k43-pshexpwin.sh CONC=1088 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-208 job=385677 run=cr-I-050-k45-c1088-s-1205T1832 start=2026-12-05T18:32:45Z min=95
