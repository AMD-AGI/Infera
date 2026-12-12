# X/016 (12-12): = X/014 (AMD recipe decode, c4608, register 420 GB per instance, NUMA-bound, pinned) + UMBP lazy_offload (host tier written only when a block leaves GPU KV; no write-through duplicate of the ~186 GB of GPU-resident blocks per instance -> effective cache ~420 + 186 GB instead of 420). X/013: server hit 0.943 vs P2D2 0.981; prefill every rank at the 32,768-token step cap (~70k tok/s/rank), queues ~1.2k per instance, decode only 8-71 requests/rank -> throughput is set by the miss rate; capacity per session is half of P2D2's (420 vs 800 GB for ~1,150 sessions per instance). One variable vs X/014, same nodes. Decides whether 023/033 get lazy too.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
XF_MORI_HEAP=16G XF_D_GMU=0.85; export XF_MORI_HEAP XF_D_GMU
K60_IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616-mc4540 MC_ENV_EXTRA="MC_IB_TIMEOUT=18 MC_RDMA_WRITE_PREFER_DEST_NIC=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_IB_TC=104"; export K60_IMAGE MC_ENV_EXTRA
ARM=arms/full-p2x4-d8-amd-recipe-lazy.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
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
# rc=0 node=crsuse2-m2m-v3-024 job=414969 run=cr-X-016-amd-recipe-decode-umbp420register-pinned-lazy-c4608-short-1212T0429 start=2026-12-12T04:29:57Z min=127
