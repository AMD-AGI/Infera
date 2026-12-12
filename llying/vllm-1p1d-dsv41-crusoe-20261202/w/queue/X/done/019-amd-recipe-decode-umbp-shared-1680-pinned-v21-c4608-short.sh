# X/019 (12-12): rerun of X/018 (X/014 + ONE shared UMBP server / 1,680 GB pool, interleaved, pinned) with GEM allocator v2.1: X/018's shared server died at 11:24 during the gates ('Memory access fault by GPU node-3': a server kernel on the device the exporter's index names read a buffer whose access was granted to the owner GPU only), so AgentX ran with no host cache (external hit 0). v2.1 grants every visible GPU access to an imported buffer (instr/gemipc; kread.hip reproduced the fault with owner-only access and passes with all-device access). New gate: UMBP servers alive and no memory fault in umbp logs.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
XF_MORI_HEAP=16G XF_D_GMU=0.85; export XF_MORI_HEAP XF_D_GMU
K60_IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616-mc4540 MC_ENV_EXTRA="MC_IB_TIMEOUT=18 MC_RDMA_WRITE_PREFER_DEST_NIC=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_IB_TC=104"; export K60_IMAGE MC_ENV_EXTRA
ARM=arms/full-p2x4-d8-amd-recipe.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7" UMBP_GB_PER_INST=420 UMBP_POOL=register UMBP_PIN=1 UMBP_SHARED=1 SESSION_AFFINITY=prefill XNF_ENGRAM_XLEG=1
export UMBP_POOL UMBP_PIN UMBP_SHARED QL_PIPELINE ARM CONC GATE DURATION WARMUP_PER_LANE XN_WIN PREFILL_GPU_GROUPS UMBP_GB_PER_INST SESSION_AFFINITY XNF_ENGRAM_XLEG
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w Q=/shared_nfs/liyingli/vllm-pd-dpsk/w/queue/X rc
    bash "$snap/pipeline_xnf.sh"; rc=$?
    if grep -q "$RUN: .*XN INFRA FAIL" "$W/logs/summary.log"; then
        touch "$Q/PAUSE"
        echo "$(date -u +%FT%TZ) $RUN: X/030 infra failure -> queue/X/PAUSE (later entries would fail the same way)" >> "$W/logs/summary.log"
    fi
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-024 job=414969 run=cr-X-014-amd-recipe-decode-umbp420register-pinned-c4608-short-1212T0213 start=2026-12-12T02:13:13Z min=136
# rc=0 node=crsuse2-m2m-v3-024 job=414969 run=cr-X-019-amd-recipe-decode-umbp-shared-1680-pinned-v21-c4608-short-1212T1303 start=2026-12-12T13:03:48Z min=130
