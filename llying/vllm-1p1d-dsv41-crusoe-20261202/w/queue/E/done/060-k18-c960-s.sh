# Node reference on the new base: k18 (k11 + k15) @ c960. Later candidates on this node are k18 + one change, compared with this
# round (one reference per node per base config).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k18-k11-dmns512.sh CONC=960; export ARM CONC
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-060-k18-c960-s-1203T1237 start=2026-12-03T12:37:17Z min=104
