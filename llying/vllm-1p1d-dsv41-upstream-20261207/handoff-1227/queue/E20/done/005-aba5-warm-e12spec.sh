# Experiment E20 (12-15 17:5x), warm-up, NOT SCORED: the first round of a job on a node is slow in c1152 runs (rule
# 12-15 16:32), and E12 / E13 were both their job's first round. Same body as E12/020 (both GPU pairs start the image
# with the same overlays as in 010), so the node's page cache, JIT caches and both pairs' GPUs are warm for 010 / 020.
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
# rc=0 node=crsuse2-m2m-v3-225 job=425795 run=cr-E20-005-aba5-warm-e12spec-1215T1738 start=2026-12-15T17:38:51Z min=26
