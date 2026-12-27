# Experiment E9 (12-15 01:07; replaces the 12-14 23:43 entry 010-aba5-72394-prio-recipe.sh before it started), pr_aba5.sh,
# phase b only (no profiler), workloads prefill1, decode512, prefill1c (seeds 101 / 1 / 104):
#   GPUs g0,g1: #72394 alone, diagnostic copy v4, comm stream from the high-priority pool with
#               DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 (ab/diag72394-v4-prio-44d.spec). The old entry's high-priority stream
#               would have changed nothing: this image's HIP runtime ignores stream priorities by default (probe
#               logs/probe/hip_queue_probe-v3-200-1215T0102.log);
#   GPUs g2,g3: #72394 alone, diagnostic copy v4, switches off (ab/diag72394-v4-44d.spec): the HW queue of every
#               dispatch of one split layer every 2048 split calls, to see whether the comm and compute kernels share a
#               queue once the gain is gone.
# Both pairs log those queue snapshots (LYL_DIAG_QSNAP_EVERY=2048).
EST_MIN=35; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc kq
    # Read-only sampler of each process's GPU queue count (scripts/kfd_queues.sh), every 15 s while the run lasts.
    bash $W/scripts/kfd_queues.sh $W/logs/prab/$RUN-kfdq.txt 15 & kq=$!
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_WORKLOADS="prefill1 decode512 prefill1c" \
        bash $W/scripts/pr_aba5.sh $W/ab/diag72394-v4-prio-44d.spec $W/ab/diag72394-v4-44d.spec "$RUN"
    rc=$?
    kill $kq 2>/dev/null
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-200 job=422808 run=cr-E9-010-aba5-72394-prio-qsnap-1215T0148 start=2026-12-15T01:48:37Z min=22
