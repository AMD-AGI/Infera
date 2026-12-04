# Screen: k33 (k24 + decode-only aiter MoE table: the E384/top-6 4096-bucket row replaced by the 2048-bucket row, tune/dmoe/
# map4096to2048, RESULT PASS) @ c960 vs E/150 (k24) on v3-030. dmv3: whole MoE call x1.03-1.10 at 2070-3072 gathered tokens
# (steps above 341 req/rank). Numerics: bf16 instead of fp8 GEMM1 intermediate -> GATE=1.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_TAG=map4096to2048; export DMOE_TAG
ARM=arms/k33-k24-dmoecsv.sh CONC=960 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-180-k33-c960-s-1204T0700 start=2026-12-04T07:00:35Z min=92
