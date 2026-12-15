# Experiment E7 (12-14 23:43), pr_aba5.sh, phase b only (no profiler): what in decode512 takes #72394's gain away
# (cr-E5: prefill1 +22.8%, decode512, prefill1c -0.9%; cr-E6 traces with rocprofiler on: no overlap at all). Both pairs run
# #72394 alone with diagnostic copy v3, workloads prefill1, decode512, prefill1c (seeds 101 / 1 / 104):
#   GPUs g0,g1: LYL_DIAG_SPLIT_EQUAL_ONLY=1 (steps whose two ranks have different token counts are not split);
#   GPUs g2,g3: MIN_TOKENS=6 (nearly every eager step is split: their collectives all run on the comm stream).
# Gain kept in prefill1c only on g0,g1: split steps with unequal sizes trigger it. Only on g2,g3: collectives on both
# streams trigger it. Neither: something else in decode512.
EST_MIN=35; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc kq
    # Read-only sampler of each process's GPU queue count (scripts/kfd_queues.sh), every 15 s while the run lasts.
    bash $W/scripts/kfd_queues.sh $W/logs/prab/$RUN-kfdq.txt 15 & kq=$!
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_WORKLOADS="prefill1 decode512 prefill1c" \
        bash $W/scripts/pr_aba5.sh $W/ab/diag72394-v3-eqonly-44d.spec $W/ab/diag72394-v3-min6-44d.spec "$RUN"
    rc=$?
    kill $kq 2>/dev/null
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-217 job=422633 run=cr-E7-010-aba5-72394-trigger-1215T0033 start=2026-12-15T00:33:04Z min=24
