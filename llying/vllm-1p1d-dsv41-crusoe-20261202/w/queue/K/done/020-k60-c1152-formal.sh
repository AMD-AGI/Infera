# K/020 (12-07): FORMAL k60 (D DEP2 on deepseek-v41-flash-8a13616) @ c1152, GATE=1 (gsm8k gate on the new D path).
# If only the K60_P=min smoke passed (queue/K/.k60-smoke-ok-pmin), run with K60_P=min.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/k60-dep2-8a13616.sh CONC=1152 GATE=1 EST_MIN=240; export ARM CONC GATE
[[ ! -e /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/.k60-smoke-ok && -e /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/.k60-smoke-ok-pmin ]] && { K60_P=min; export K60_P; }
# 12-07: smoke passed only on the retry with D GMU 0.89 (0.92 -> "too many resources requested for launch" at bring-up).
K60_D_GMU=0.89; export K60_D_GMU
[[ -s /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env ]] && { set -a; source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/K/k60_mem.env; set +a; }
# rc=0 node=crsuse2-m2m-v3-244 job=391340 run=cr-K-020-k60-c1152-formal-1207T1156 start=2026-12-07T11:56:13Z min=177
