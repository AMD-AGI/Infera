# Experiment E12 (12-15 01:41), pr_aba5.sh, phase b only (no profiler), workloads prefill1, prefill1b, decode512,
# prefill1c (seeds 101 / 103 / 1 / 104). Baselines for DEBUG_HIP_DYNAMIC_QUEUES=0, which kept #72394's gain after
# decode512 in cr-E11 pair 1 (prefill1 129,684 -> prefill1c 131,790 tok/s):
#   GPUs g0,g1: the image as shipped + DEBUG_HIP_DYNAMIC_QUEUES=0 (ab/aaa-static-44d.spec);
#   GPUs g2,g3: the recipe's prefill setting without #72394 + DEBUG_HIP_DYNAMIC_QUEUES=0 (ab/recipeA-static-44d.spec).
EST_MIN=40; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc kq
    # Read-only sampler of each process's GPU queue count (scripts/kfd_queues.sh), every 15 s while the run lasts.
    bash $W/scripts/kfd_queues.sh $W/logs/prab/$RUN-kfdq.txt 15 & kq=$!
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_WORKLOADS="prefill1 prefill1b decode512 prefill1c" \
        bash $W/scripts/pr_aba5.sh $W/ab/aaa-static-44d.spec $W/ab/recipeA-static-44d.spec "$RUN"
    rc=$?
    kill $kq 2>/dev/null
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
