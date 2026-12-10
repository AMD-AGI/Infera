# XF/010 (12-10, two-node FULL-SCALE stage, bring-up; run_queue_xn.sbatch + scripts/pipeline_xnf.sh): "AMD recipe decode".
# Layout: node A = four independent prefill instances (each DP2, k50's prefill as it runs on the 8a13616 image) on GPU pairs
# 0,1 / 2,3 / 4,5 / 6,7, one UMBP server each (200 GB), one shared Engram host table (instr/engram_xleg.py), etcd and one
# router (kv-aware + session affinity on the prefill side, 4 instances x 2 ranks = 8 targets); node B = one 8-GPU decode
# instance with AMD's DEP8 recipe (MegaMoE + MoRI + fused_ep8 + S49 + amd_kernels) sized for full load (512 requests per rank,
# MNBT 2048, 92 graph sizes up to 1,536 rows, MoRI heap 32G, GMU 0.86): arms/full-p2x4-d8-amd-recipe.sh.
# Run: full gate (cross-node Mooncake preflight, smoke with 4 prefill + 1 decode workers and the cross-node rail check, Engram
# sharing check, gsm8k + needle 16k/64k/128k, kv-aware) -> golden restart -> JIT warm-up -> SHORT scored AgentX window
# (DURATION 1200 s, 1 warmup request per lane) at c4608 = 4 x k50's best P2D2 point (c1152) = 576 sessions per decode rank.
# Bring-up only, not a formal point (the user decides formal runs later).
# On failure: "XN INFRA FAIL" (preflight / RDMA / a prefill instance / Engram sharing / UMBP: the next entries share all of it)
# -> queue/X/PAUSE, the job ends after this entry and releases both nodes; any other failure (decode side = this recipe at
# full scale) -> the queue goes on with 020 (a different decode MoE path).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
QL_PIPELINE=pipeline_xnf.sh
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
# rc=143 node=crsuse2-m2m-v3-033 job=403629 run=cr-X-030-full-amd-recipe-decode-bringup-c4608-short-1210T1631 start=2026-12-10T16:31:28Z min=50
