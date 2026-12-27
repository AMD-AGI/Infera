# pr_aba.sh (12-14 09:58): same-GPU ABA, one per pair of GPUs: GPUs g0,g1 #72388 (A = the image), GPUs g2,g3 decode MoE combine overlap (A = the image + #72385).
# Phases a1 (configuration A) / b (the PR) / a2 (A again), both pairs in step; replaces the simultaneous main / pr rounds.
EST_MIN=110; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_aba.sh $W/ab/pr72388-44d.spec $W/ab/prdmo-aba-44d.spec "$RUN"
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-222 job=419967 run=cr-UB2-060-aba-72388-dmo-1214T1011 start=2026-12-14T10:11:22Z min=90
