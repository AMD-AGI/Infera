# Experiment E9 (12-14 23:43), pr_aba5.sh, phase b only (no profiler), workloads prefill1, prefill1b, decode512,
# prefill1c (seeds 101 / 103 / 1 / 104):
#   GPUs g0,g1: #72394 alone, diagnostic copy v3 with LYL_DIAG_COMM_STREAM=high (high-priority pool stream);
#   GPUs g2,g3: #72394 in the recipe's prefill setting with v3 (switches off): it lost the gain from its second workload on
#   in cr-E2 / cr-E5; v3 shows whether its first workload had split steps with unequal sizes.
EST_MIN=40; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc kq
    # Read-only sampler of each process's GPU queue count (scripts/kfd_queues.sh), every 15 s while the run lasts.
    bash $W/scripts/kfd_queues.sh $W/logs/prab/$RUN-kfdq.txt 15 & kq=$!
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_WORKLOADS="prefill1 prefill1b decode512 prefill1c" \
        bash $W/scripts/pr_aba5.sh $W/ab/diag72394-v3-highstream-44d.spec $W/ab/diag72394-recipe-v3-44d.spec "$RUN"
    rc=$?
    kill $kq 2>/dev/null
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
