# XF/030 (12-10, two-node FULL-SCALE stage, bring-up; run_queue_xn.sbatch + scripts/pipeline_xnf.sh): "scaled baseline decode"
# = the literal two-node extension of today's best 4-GPU deployment (k50), on the MAIN image (9c1d45c2) for both nodes:
# node A = four prefill instances with k50's FULL prefill (incl. the two prefill patches the 8a13616 arms cannot use),
# node B = one 8-GPU decode instance with DP8 attention and the MoE tensor-parallel across the 8 ranks (no expert
# parallelism), k50's decode scheduling shell (512 requests per rank, MNBT 4096, graphs to 2304 rows, GMU 0.945), minus the
# k50 decode patches that only work between 2 ranks (listed in arms/full-p2x4-d8-scaled-baseline-tp8moe.sh).
# No S49 lookup (XN_EXPERT_PERM=none: no expert parallelism). Run and failure handling as 010 (read it); same c4608.
# Note: the prefill differs from 010/020 (main image vs 8a13616), so 030 vs 010/020 is not a decode-only comparison end to
# end; the decode step bins per running requests per rank still compare the decode instances directly.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
ARM=arms/full-p2x4-d8-scaled-baseline-tp8moe.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7" UMBP_GB_PER_INST=200 SESSION_AFFINITY=prefill XNF_ENGRAM_XLEG=1 XN_EXPERT_PERM=none
export QL_PIPELINE ARM CONC GATE DURATION WARMUP_PER_LANE XN_WIN PREFILL_GPU_GROUPS UMBP_GB_PER_INST SESSION_AFFINITY XNF_ENGRAM_XLEG XN_EXPERT_PERM
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w Q=/shared_nfs/liyingli/vllm-pd-dpsk/w/queue/XF rc
    bash "$snap/pipeline_xnf.sh"; rc=$?
    if grep -q "$RUN: .*XN INFRA FAIL" "$W/logs/summary.log"; then
        touch "$Q/PAUSE"
        echo "$(date -u +%FT%TZ) $RUN: XF/030 infra failure -> queue/XF/PAUSE" >> "$W/logs/summary.log"
    fi
    return $rc
}
