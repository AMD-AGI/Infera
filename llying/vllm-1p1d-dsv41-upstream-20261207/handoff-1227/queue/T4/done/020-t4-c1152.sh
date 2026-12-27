# T4 020 (12-15 17:2x): ABA B, the tier-4 image (kit-t4 20b31117e: SPF as an Ordering on #73258 + the rebuilt connector
# lookahead); same flags (--scheduling-policy shortest_prefill_first, UMBP lookup_prefetch_limit 8), same u16 overlays.
# Body = 010 with IMAGE / IMAGE_TAR_X replaced.
# Same-node control for 010-u16-c1152-pstatic.sh in this queue (12-15 02:41): queue/UA/done/030-u16-c1152-r2.sh unchanged (default HIP queues).
# ABA pair, round 3 (user 12-14: u16, k50old, u16 on one node; mean of the two u16 rounds vs k50old). Same as 010-u16-c1152.
# FORMAL u16 @ c1152 (crusoe port of AUS q76 round 1): the upstream recipe = image built from Infera
# llying/dsv41-upstream-wip 3e836a927 (vLLM 899943466 + the vllm-prs.txt PR stack incl. the split comm stream fix) +
# overlays w/overlay/u16 (fused Q RoPE, FP8 combine follow-up, decode MoE combine overlap in decode only) + the fused Q
# RoPE aiter files (w/overlay/rope/aiter). Same queue job / node as 020-k50old (strict same-node pair).
# The upstream pipeline on AUS runs without runtime vLLM patches: set the pipeline_cr.sh defaults that differ explicitly.
IMAGE=infera-vllm-dsv41:20b31117e8d0-nc0e35334-m89994346-p95daf6e5
IMAGE_TAR_X=/shared_nfs/liyingli/images/infera-vllm-dsv41_20b31117e8d0-nc0e35334-m89994346-p95daf6e5.tar
SP=/usr/local/lib/python3.14/dist-packages
ARM=arms/u16-dmo.sh CONC=1152 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off EST_MIN=200
EXTRA_INSTR="" AUX_PRIO=0 PROFILE_AT=0 STEPLOG=1 FP8_COMBINE=1 ROUTER_BACKLOG_SHIM=0
THP_OFF=0 UVA_VMM=0 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0
export IMAGE IMAGE_TAR_X SP ARM CONC GATE UMBP_GB SESSION_AFFINITY EST_MIN EXTRA_INSTR AUX_PRIO PROFILE_AT STEPLOG \
    FP8_COMBINE ROUTER_BACKLOG_SHIM THP_OFF UVA_VMM DP_NEVER_PAUSE HOSTALLOC_LOG
# rc=0 node=crsuse2-m2m-v3-019 job=425798 run=cr-T4-020-t4-c1152-1215T2213 start=2026-12-15T22:13:29Z min=137
