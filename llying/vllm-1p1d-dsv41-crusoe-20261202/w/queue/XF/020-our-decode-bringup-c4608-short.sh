# XF/020 (12-10, two-node FULL-SCALE stage, bring-up; run_queue_xn.sbatch + scripts/pipeline_xnf.sh): "our decode".
# Same layout, prefill side, run and failure handling as 010 (read it); the decode instance on node B is DEP8 with our
# expert-parallel MoE instead of MegaMoE: aiter a4w4 experts on MoRI EPv1 + MXFP4 dispatch + zero-copy p2p combine
# (instr/d_mori_fp4), fused_ep8 off, stock expert placement, MoRI heap 16G, GMU 0.88; the same scheduling shell as 010
# (512 requests per rank, MNBT 2048, the same 92 graph sizes): arms/full-p2x4-d8-our-a4w4-mori-fp4.sh. Same c4608 as 010,
# so the decode step bins at equal running requests per rank compare the two DEP8 MoE paths on the same pair of nodes.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
ARM=arms/full-p2x4-d8-our-a4w4-mori-fp4.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7" UMBP_GB_PER_INST=200 SESSION_AFFINITY=prefill XNF_ENGRAM_XLEG=1
export QL_PIPELINE ARM CONC GATE DURATION WARMUP_PER_LANE XN_WIN PREFILL_GPU_GROUPS UMBP_GB_PER_INST SESSION_AFFINITY XNF_ENGRAM_XLEG
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w Q=/shared_nfs/liyingli/vllm-pd-dpsk/w/queue/XF rc
    bash "$snap/pipeline_xnf.sh"; rc=$?
    if grep -q "$RUN: .*XN INFRA FAIL" "$W/logs/summary.log"; then
        touch "$Q/PAUSE"
        echo "$(date -u +%FT%TZ) $RUN: XF/020 infra failure -> queue/XF/PAUSE (later entries would fail the same way)" >> "$W/logs/summary.log"
    fi
    return $rc
}
