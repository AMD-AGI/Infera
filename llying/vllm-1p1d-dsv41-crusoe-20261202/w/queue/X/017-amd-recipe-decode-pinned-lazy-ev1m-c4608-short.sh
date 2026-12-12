# X/017 (12-12): = X/016 (AMD recipe decode, c4608, register 420 GB, NUMA-bound, pinned, lazy_offload) + kv_event_max_objects 1,048,576 (arms/full-p2x4-d8-amd-recipe-lazy-ev1m.sh): the router sees all host-cached prefixes, so replays of a conversation stay on one instance. X/014 miss breakdown (analysis/miss-breakdown): prefill-only miss 11.5 % vs P2D2 3.85 %: ~0.2 pt workload, ~2.5 pt replays split over instances, ~5 pt evicted warm-up carry-over (4 cold ranks hit 0.58-0.70). One variable vs X/016, same nodes. If X/016 shows lazy hurts, switch to a non-lazy ev1m arm before this entry is claimed.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
XF_MORI_HEAP=16G XF_D_GMU=0.85; export XF_MORI_HEAP XF_D_GMU
K60_IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616-mc4540 MC_ENV_EXTRA="MC_IB_TIMEOUT=18 MC_RDMA_WRITE_PREFER_DEST_NIC=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_IB_TC=104"; export K60_IMAGE MC_ENV_EXTRA
ARM=arms/full-p2x4-d8-amd-recipe-lazy-ev1m.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7" UMBP_GB_PER_INST=420 UMBP_POOL=register UMBP_PIN=1 SESSION_AFFINITY=prefill XNF_ENGRAM_XLEG=1
export UMBP_POOL UMBP_PIN QL_PIPELINE ARM CONC GATE DURATION WARMUP_PER_LANE XN_WIN PREFILL_GPU_GROUPS UMBP_GB_PER_INST SESSION_AFFINITY XNF_ENGRAM_XLEG
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w Q=/shared_nfs/liyingli/vllm-pd-dpsk/w/queue/X rc
    bash "$snap/pipeline_xnf.sh"; rc=$?
    if grep -q "$RUN: .*XN INFRA FAIL" "$W/logs/summary.log"; then
        touch "$Q/PAUSE"
        echo "$(date -u +%FT%TZ) $RUN: X/030 infra failure -> queue/X/PAUSE (later entries would fail the same way)" >> "$W/logs/summary.log"
    fi
    return $rc
}
