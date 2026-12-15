# Experiment E13 (12-15 01:41), pr_aba5.sh, phase b only (no profiler), workloads prefill1, prefill1b, decode512,
# prefill1c (seeds 101 / 103 / 1 / 104). #72394 with DEBUG_HIP_DYNAMIC_QUEUES=0:
#   GPUs g0,g1: #72394 in the recipe's prefill setting, diagnostic copy v4 (ab/diag72394-recipe-v4-static-44d.spec); in
#               cr-E11 pair 2 (dynamic queues) its RCCL and expert kernels shared one HW queue in every snapshot;
#   GPUs g2,g3: #72394 alone, diagnostic copy v4 (ab/diag72394-v4-static-44d.spec), second run of cr-E11 pair 1: which
#               queue a stream gets depends on the process, so one run that kept the gain is not enough.
# Both pairs log queue snapshots every 2048 split calls (LYL_DIAG_QSNAP_EVERY=2048).
EST_MIN=40; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc kq
    # Read-only sampler of each process's GPU queue count (scripts/kfd_queues.sh), every 15 s while the run lasts.
    bash $W/scripts/kfd_queues.sh $W/logs/prab/$RUN-kfdq.txt 15 & kq=$!
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_WORKLOADS="prefill1 prefill1b decode512 prefill1c" \
        bash $W/scripts/pr_aba5.sh $W/ab/diag72394-recipe-v4-static-44d.spec $W/ab/diag72394-v4-static-44d.spec "$RUN"
    rc=$?
    kill $kq 2>/dev/null
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
