# X/030 (P8D8 M1 bring-up, 12-10 user: no formal runs in M1): "our decode" D8 (DEP8 + k62c a4w4 + FP4 dispatch + p2p) start-up + gates + SHORT 1200 s window, to verify it runs at EP8 before the full P8D8.
# on MoRI EPv1 + d_mori_fp4 FP4 dispatch + p2p combine) instead of MegaMoE + fused_ep8 + S49. Same c as 020 (see there)
# so the D step bins at equal running requests per rank compare the two EP8 MoE paths on the same nodes.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/x02-p2-d8dep8k62c.sh CONC=512 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=200
export ARM CONC GATE DURATION WARMUP_PER_LANE XN_WIN
entry_main() { bash "$snap/pipeline_xn.sh"; }
# rc=0 node=crsuse2-m2m-v3-033 job=403629 run=cr-X-020-x02-bringup-c512-short-1210T1528 start=2026-12-10T15:28:38Z min=62
