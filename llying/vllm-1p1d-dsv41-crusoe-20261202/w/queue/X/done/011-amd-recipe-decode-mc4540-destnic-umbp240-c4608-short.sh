# X/011 (12-11 rerun of X/010 with UMBP 240 GB: at 280 GB node 0 fell below its 68.9 GiB reserve and the Engram table fell back to /dev/shm = INVALID): AMD recipe decode, full scale c4608, UMBP 280 GB, image 8a13616-mc4540 with MC_RDMA_WRITE_PREFER_DEST_NIC=1 + MC_IB_TIMEOUT=18. Doubles as the transport check: smoke rail check, B retx/seq_err counters, "transfer engine returned -1" count.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
XF_MORI_HEAP=16G XF_D_GMU=0.85; export XF_MORI_HEAP XF_D_GMU
K60_IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616-mc4540 MC_ENV_EXTRA="MC_IB_TIMEOUT=18 MC_RDMA_WRITE_PREFER_DEST_NIC=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_IB_TC=104"; export K60_IMAGE MC_ENV_EXTRA
ARM=arms/full-p2x4-d8-amd-recipe.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7" UMBP_GB_PER_INST=240 SESSION_AFFINITY=prefill XNF_ENGRAM_XLEG=1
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
# rc=0 node=crsuse2-m2m-v3-014 job=411652 run=cr-X-011-amd-recipe-decode-mc4540-destnic-umbp240-c4608-short-1211T1723 start=2026-12-11T17:23:57Z min=321
