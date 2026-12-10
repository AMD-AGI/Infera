# X/036 (12-10 rerun of X/035 after a first-request smoke false failure; smoke now retries once): re-run of X/030 (AMD recipe decode, full scale) with MoRI heap 16G (AMD #5383 value) instead of 32G. X/030: heap 32G + GMU 0.85 left node B VRAM at 286/288 GiB; the golden restart crawled (CUDA-graph capture 113 s per size, KFD queue evictions ~11 min per decode worker).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
XF_MORI_HEAP=16G XF_D_GMU=0.85; export XF_MORI_HEAP XF_D_GMU
ARM=arms/full-p2x4-d8-amd-recipe.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7" UMBP_GB_PER_INST=200 SESSION_AFFINITY=prefill XNF_ENGRAM_XLEG=1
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
# rc=143 node=crsuse2-m2m-v3-040 job=406564 run=cr-X-036-full-amd-recipe-decode-heap16-c4608-short-rerun-1210T1803 start=2026-12-10T18:03:09Z min=95
