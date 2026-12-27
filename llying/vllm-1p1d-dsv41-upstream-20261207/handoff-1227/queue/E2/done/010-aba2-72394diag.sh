# Experiment E2 (12-14 18:40), pr_aba2.sh: GPUs g0,g1 = #72394 alone with the diagnostic split_ag_rs.py
# (ab/diag72394-44d.spec, otherwise the first ABA's configurations); GPUs g2,g3 = #72394 in the recipe's prefill setting
# (ab/diag72394-recipe-44d.spec: both configurations with #72385 + #72388, long-prefill threshold 8192).
# Workloads: prefill1 (decode-free steps), prefill (repeats the first ABA's), decode, gsm8k.
EST_MIN=110; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_WORKLOADS="prefill1 prefill decode gsm8k" \
        bash $W/scripts/pr_aba2.sh $W/ab/diag72394-44d.spec $W/ab/diag72394-recipe-44d.spec "$RUN"
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-200 job=421385 run=cr-E2-010-aba2-72394diag-1214T1825 start=2026-12-14T18:25:36Z min=89
