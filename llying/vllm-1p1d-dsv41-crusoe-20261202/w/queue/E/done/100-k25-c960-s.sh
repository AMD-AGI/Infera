# Screen: k25 (k23 + prefill routed top-k as the single-kernel Triton dsv4_topk, VPD_D_TOPK1 on the prefill leg) @ c960 vs E/080
# (k23 @ c960) on this node. Expected P full step -1..-2 ms of ~250 (analysis/p-step-breakdown.zh-CN.md #5): judge on the
# steplog-p full-step fit intercept, end-to-end cannot resolve this. Check prefill.log "[d_topk_single] patched" and
# "dsv4_topk on (16384, 384) rows" on both ranks. Numerics differ only at near-ties -> GATE=1.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_screen.inc
ARM=arms/k25-k23-ptopk1.sh CONC=960 GATE=1 AX_RETRY_S=99999; export ARM CONC GATE AX_RETRY_S
# rc=0 node=crsuse2-m2m-v3-030 job=379209 run=cr-E-100-k25-c960-s-1203T1907 start=2026-12-03T19:07:30Z min=97
