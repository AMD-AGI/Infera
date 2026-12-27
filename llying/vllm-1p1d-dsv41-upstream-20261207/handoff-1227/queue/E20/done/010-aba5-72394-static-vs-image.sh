# Experiment E20 (12-15 17:5x): E12/020 again, after the warm-up 005 on the same node (E12 was its job's first round).
# Body unchanged from queue/E12/done/020-aba5-72394-static-vs-image.sh; its header follows.
# Experiment E12 (12-15 01:45; replaces queue-replaced/E12/010-aba5-static-baselines.sh, which put the baselines on
# another job and so another machine than the runs they are baselines for). pr_aba5.sh, phase b only (no profiler),
# workloads prefill1, prefill1b, decode512, prefill1c (seeds 101 / 103 / 1 / 104), both pairs with
# DEBUG_HIP_DYNAMIC_QUEUES=0, which kept #72394's gain after decode512 in cr-E11 pair 1 (prefill1c 131,790 tok/s):
#   GPUs g0,g1: the image as shipped + DEBUG_HIP_DYNAMIC_QUEUES=0 (ab/aaa-static-44d.spec): the baseline, same machine,
#               same time;
#   GPUs g2,g3: #72394 alone, diagnostic copy v4 + DEBUG_HIP_DYNAMIC_QUEUES=0 (ab/diag72394-v4-static-44d.spec), second
#               run of cr-E11 pair 1: which queue a stream gets depends on the process, so one run is not enough.
# Pair 2 logs queue snapshots every 2048 split calls (LYL_DIAG_QSNAP_EVERY=2048).
EST_MIN=40; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc kq
    # Read-only sampler of each process's GPU queue count (scripts/kfd_queues.sh), every 15 s while the run lasts.
    bash $W/scripts/kfd_queues.sh $W/logs/prab/$RUN-kfdq.txt 15 & kq=$!
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_WORKLOADS="prefill1 prefill1b decode512 prefill1c" \
        bash $W/scripts/pr_aba5.sh $W/ab/aaa-static-44d.spec $W/ab/diag72394-v4-static-44d.spec "$RUN"
    rc=$?
    kill $kq 2>/dev/null
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-225 job=425795 run=cr-E20-010-aba5-72394-static-vs-image-1215T1805 start=2026-12-15T18:05:49Z min=26
