# X/024 (12-12): our decode (DEP8 a4w4 + FP4 dispatch + p2p combine) on the new best cache config: = X/023 + UMBP_SHARED=1 (one shared 1,680 GB pool, interleaved, pinned, GEM allocator v2.1), i.e. X/019 with our decode instead of the AMD recipe. X/019 (AMD recipe, shared pool): 382,418 tok/s/GPU, hit 0.956, interactivity 119. Same nodes.
# Same layout, prefill side, run and failure handling as 010 (read it); the decode instance on node B is DEP8 with our
# expert-parallel MoE instead of MegaMoE: aiter a4w4 experts on MoRI EPv1 + MXFP4 dispatch + zero-copy p2p combine
# (instr/d_mori_fp4), fused_ep8 off, stock expert placement, MoRI heap 16G, GMU 0.88; the same scheduling shell as 010
# (512 requests per rank, MNBT 2048, the same 92 graph sizes): arms/full-p2x4-d8-our-a4w4-mori-fp4.sh. Same c4608 as 010,
# so the decode step bins at equal running requests per rank compare the two DEP8 MoE paths on the same pair of nodes.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
K60_IMAGE=infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616-mc4540 MC_ENV_EXTRA="MC_IB_TIMEOUT=18 MC_RDMA_WRITE_PREFER_DEST_NIC=1 MC_ENABLE_DEST_DEVICE_AFFINITY=1 MC_IB_TC=104"; export K60_IMAGE MC_ENV_EXTRA
ARM=arms/full-p2x4-d8-our-a4w4-mori-fp4.sh CONC=4608 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=240
PREFILL_GPU_GROUPS="0,1 2,3 4,5 6,7" UMBP_GB_PER_INST=420 UMBP_POOL=register UMBP_PIN=1 UMBP_SHARED=1 SESSION_AFFINITY=prefill XNF_ENGRAM_XLEG=1
export UMBP_POOL UMBP_PIN UMBP_SHARED QL_PIPELINE ARM CONC GATE DURATION WARMUP_PER_LANE XN_WIN PREFILL_GPU_GROUPS UMBP_GB_PER_INST SESSION_AFFINITY XNF_ENGRAM_XLEG
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w Q=/shared_nfs/liyingli/vllm-pd-dpsk/w/queue/X rc
    bash "$snap/pipeline_xnf.sh"; rc=$?
    if grep -q "$RUN: .*XN INFRA FAIL" "$W/logs/summary.log"; then
        touch "$Q/PAUSE"
        echo "$(date -u +%FT%TZ) $RUN: X/040 infra failure -> queue/X/PAUSE (later entries would fail the same way)" >> "$W/logs/summary.log"
    fi
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-024 job=414969 run=cr-X-023-our-decode-umbp420register-c4608-short-1212T0848 start=2026-12-12T08:48:28Z min=139
