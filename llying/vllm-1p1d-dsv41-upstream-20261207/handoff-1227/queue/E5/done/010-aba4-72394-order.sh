# Experiment E5 (12-14 22:00), pr_aba4.sh: does #72394's gain on pure-prefill steps depend on what the server ran
# before? cr-E2 (v3-200 GPUs 4,5): prefill1 as the first workload +19.9%; cr-E4 (same GPUs): prefill1 after prefill /
# decode / decode512 -0.3% (engine-side prefill time per request -20% vs -7%). Workloads: prefill1, prefill1b (another
# pure prefill right after), decode512, prefill1c (pure prefill after decode512); seeds 101 / 103 / 1 / 104 (no shared prompts).
# GPUs g0,g1 = #72394 alone (ab/diag72394-v2-44d.spec); GPUs g2,g3 = #72394 in the recipe's prefill setting
# (ab/diag72394-recipe-v2-44d.spec). Diagnostic copy v2 logs every 2048 split calls with the caching allocator's counters.
EST_MIN=75; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_WORKLOADS="prefill1 prefill1b decode512 prefill1c" \
        bash $W/scripts/pr_aba4.sh $W/ab/diag72394-v2-44d.spec $W/ab/diag72394-recipe-v2-44d.spec "$RUN"
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-200 job=422233 run=cr-E5-010-aba4-72394-order-1214T2155 start=2026-12-14T21:55:28Z min=80
