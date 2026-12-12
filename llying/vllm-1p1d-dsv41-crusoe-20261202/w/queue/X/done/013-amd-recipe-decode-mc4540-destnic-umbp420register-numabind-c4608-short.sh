# X/013 (12-11): AMD recipe decode, full scale c4608, UMBP_POOL=register at 420 GB per instance, each pool NUMA-bound to its instance (umbp_numa_bind: p0,p1 -> node 0; p2,p3 -> node 1). X/012 (450 GB unbound) put the pools on node 0, the Engram table failed its node-0 reserve and engram_xleg hung on "AF_UNIX path too long" (both fixed). Budget: node 0 ~110 GiB above reserve at Engram creation. 420 GB < InferenceX 449 GB per 2-GPU worker at dram-utilization 0.6.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
XF_MORI_HEAP=16G XF_D_GMU=0.85; export XF_MORI_HEAP XF_D_GMU
K60_IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616-mc4540 MC_ENV_EXTRA="MC_IB_TIMEOUT=18 MC_RDMA_WRITE_PREFER_DEST_NIC=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_IB_TC=104"; export K60_IMAGE MC_ENV_EXTRA
ARM=arms/full-p2x4-d8-amd-recipe.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7" UMBP_GB_PER_INST=420 UMBP_POOL=register SESSION_AFFINITY=prefill XNF_ENGRAM_XLEG=1
export UMBP_POOL QL_PIPELINE ARM CONC GATE DURATION WARMUP_PER_LANE XN_WIN PREFILL_GPU_GROUPS UMBP_GB_PER_INST SESSION_AFFINITY XNF_ENGRAM_XLEG
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w Q=/shared_nfs/liyingli/vllm-pd-dpsk/w/queue/X rc
    bash "$snap/pipeline_xnf.sh"; rc=$?
    if grep -q "$RUN: .*XN INFRA FAIL" "$W/logs/summary.log"; then
        touch "$Q/PAUSE"
        echo "$(date -u +%FT%TZ) $RUN: X/030 infra failure -> queue/X/PAUSE (later entries would fail the same way)" >> "$W/logs/summary.log"
    fi
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-024 job=414969 run=cr-X-013-amd-recipe-decode-mc4540-destnic-umbp420register-numabind-c4608-short-1211T2355 start=2026-12-11T23:55:08Z min=138
