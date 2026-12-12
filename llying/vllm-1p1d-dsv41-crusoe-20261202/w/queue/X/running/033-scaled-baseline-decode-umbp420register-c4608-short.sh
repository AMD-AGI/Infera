# X/033 (12-11): scaled baseline decode, full scale c4608, same host cache as X/013 (UMBP_POOL=register 420 GB per instance, NUMA-bound) and same transport (8a13616-mc4540 / 9c1d45c2-mc4540, PREFER_DEST_NIC + IB_TIMEOUT). Run only after X/013 passes. 12-12: + UMBP_PIN=1 (pinned pools, as X/014).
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
K60_IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616-mc4540 MC_ENV_EXTRA="MC_IB_TIMEOUT=18 MC_RDMA_WRITE_PREFER_DEST_NIC=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_IB_TC=104"; export K60_IMAGE MC_ENV_EXTRA
IMAGE_MAIN_MC=infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2-mc4540; export IMAGE_MAIN_MC
ARM=arms/full-p2x4-d8-scaled-baseline-tp8moe.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7" UMBP_GB_PER_INST=420 UMBP_POOL=register UMBP_PIN=1 SESSION_AFFINITY=prefill XNF_ENGRAM_XLEG=1 XN_EXPERT_PERM=none
export UMBP_POOL UMBP_PIN QL_PIPELINE ARM CONC GATE DURATION WARMUP_PER_LANE XN_WIN PREFILL_GPU_GROUPS UMBP_GB_PER_INST SESSION_AFFINITY XNF_ENGRAM_XLEG XN_EXPERT_PERM
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w Q=/shared_nfs/liyingli/vllm-pd-dpsk/w/queue/X rc
    bash "$snap/pipeline_xnf.sh"; rc=$?
    if grep -q "$RUN: .*XN INFRA FAIL" "$W/logs/summary.log"; then
        touch "$Q/PAUSE"
        echo "$(date -u +%FT%TZ) $RUN: X/050 infra failure -> queue/X/PAUSE" >> "$W/logs/summary.log"
    fi
    return $rc
}
