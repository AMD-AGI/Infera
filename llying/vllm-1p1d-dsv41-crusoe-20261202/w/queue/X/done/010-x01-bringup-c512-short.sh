# X/010 (12-10, P8D8 M1 bring-up, two nodes: run_queue_xn.sbatch): x01 = P k50 (node A GPUs 0,1) + D8 DEP8 AMD recipe
# (node B, 8 GPUs) over cross-node Mooncake RDMA. Full gate (cross-node Mooncake preflight with this image, smoke incl.
# the cross-node rail check, gsm8k + needle 16k/64k/128k, kv-aware, golden restart, JIT warm-up) and then a SHORT scored
# AgentX window (DURATION 1200 s, 1 warmup request per lane) at c512 so the scoring / analysis path is exercised on two
# nodes before any formal hour is spent. Not a formal point.
# On failure: "XN INFRA FAIL" (preflight / RDMA / prefill side: every later entry would fail the same way) -> queue/X/PAUSE
# (the job ends after this entry, both nodes are released); any other failure (decode side = the x01 recipe) -> park
# 020 (x01 formal) in queue/X/parked/ and let 030 (x02, a different decode MoE path) try.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
ARM=arms/x01-p2-d8dep8mega.sh CONC=512 GATE=1 DURATION=1200 WARMUP_PER_LANE=1 XN_WIN="300 1200" EST_MIN=200
export ARM CONC GATE DURATION WARMUP_PER_LANE XN_WIN
entry_main() {
    local W=/shared_nfs/liyingli/vllm-pd-dpsk/w Q=/shared_nfs/liyingli/vllm-pd-dpsk/w/queue/X rc
    bash "$snap/pipeline_xn.sh"; rc=$?
    if grep -q "$RUN: .*XN INFRA FAIL" "$W/logs/summary.log"; then
        touch "$Q/PAUSE"
        echo "$(date -u +%FT%TZ) $RUN: X/010 infra failure -> queue/X/PAUSE (later entries would fail the same way)" >> "$W/logs/summary.log"
    elif grep -q "$RUN: NOT STARTED" "$W/logs/summary.log"; then
        :   # queue_loop.sh puts the entry back and retries (busy GPUs / ports / image): not a verdict on x01
    elif ! grep -q "$RUN: XN GATE PASSED" "$W/logs/summary.log"; then
        mkdir -p "$Q/parked"; mv "$Q"/020-x01-*.sh "$Q/parked/" 2>/dev/null
        echo "$(date -u +%FT%TZ) $RUN: X/010 x01 did not pass the gate (decode side) -> 020 parked, 030 (x02) next" >> "$W/logs/summary.log"
    fi
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-033 job=403629 run=cr-X-010-x01-bringup-c512-short-1210T1418 start=2026-12-10T14:18:43Z min=69
