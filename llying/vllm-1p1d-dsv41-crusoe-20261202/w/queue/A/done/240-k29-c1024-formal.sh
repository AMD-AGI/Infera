# FORMAL (3600 s) k29 (k24 + prefill 32k steps + prefill GMU 0.93) @ c1024 on v3-059: one variable vs A/230 (k24 @ c1024).
# E/130 showed P time per token -15% with no OOM; at c1024 P queueing should start to matter. Judge on P wait / queue time,
# TTFT, D running reqs and tok/s/GPU.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k29-k24-k27p.sh CONC=1024 GATE=0 EST_MIN=190; export ARM CONC GATE
# rc=143 node=crsuse2-m2m-v3-059 job=377382 run=cr-A-240-k29-c1024-formal-1204T0209 start=2026-12-04T02:09:52Z min=1
