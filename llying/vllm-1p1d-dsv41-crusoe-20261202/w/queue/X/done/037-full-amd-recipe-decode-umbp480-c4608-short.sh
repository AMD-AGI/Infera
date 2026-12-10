# X/037 (12-10): rerun of X/036 (full scale, AMD recipe decode, MoRI heap 16G) with UMBP 480 GB per prefill instance (was 200): at c4608 each instance serves ~1,150 sessions like P2D2 at c1152 (800 GB), so 200 GB gave 0% UMBP hits and a 10x slower warmup.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
XF_MORI_HEAP=16G XF_D_GMU=0.85; export XF_MORI_HEAP XF_D_GMU
ARM=arms/full-p2x4-d8-amd-recipe.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7" UMBP_GB_PER_INST=480 SESSION_AFFINITY=prefill XNF_ENGRAM_XLEG=1
export QL_PIPELINE ARM CONC GATE DURATION WARMUP_PER_LANE XN_WIN PREFILL_GPU_GROUPS UMBP_GB_PER_INST SESSION_AFFINITY XNF_ENGRAM_XLEG
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w Q=/shared_nfs/liyingli/vllm-pd-dpsk/w/queue/X rc
    bash "$snap/pipeline_xnf.sh"; rc=$?
    if grep -q "$RUN: .*XN INFRA FAIL" "$W/logs/summary.log"; then
        touch "$Q/PAUSE"
        echo "$(date -u +%FT%TZ) $RUN: X/030 infra failure -> queue/X/PAUSE (later entries would fail the same way)" >> "$W/logs/summary.log"
    fi
    return $rc
}
# rc=143 node=crsuse2-m2m-v3-040 job=406564 run=cr-X-037-full-amd-recipe-decode-umbp480-c4608-short-1210T1939 start=2026-12-10T19:39:15Z min=30
