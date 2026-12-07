# Screen: k39 @ c1216 again on v3-208 -- I/010 was a slow first round (TTFT p50 26 s, window 723k; node_prime left page cache).
# Real head for I/020 (k42) and I/025 (k43).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
DMOE_A4_TAG=a4map4096to2048s; export DMOE_A4_TAG
ARM=arms/k39-k38-k27p.sh CONC=1216 GATE=1 EST_MIN=115 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-208 job=385677 run=cr-I-015-k39-c1216-head2-s-1205T0820 start=2026-12-05T08:20:12Z min=101
