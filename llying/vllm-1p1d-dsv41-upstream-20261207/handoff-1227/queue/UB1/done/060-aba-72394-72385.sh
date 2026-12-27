# pr_aba.sh (12-14 09:58): same-GPU ABA, one per pair of GPUs: GPUs g0,g1 #72394 (A = the image), GPUs g2,g3 #72385 (A = the image).
# Phases a1 (configuration A) / b (the PR) / a2 (A again), both pairs in step; replaces the simultaneous main / pr rounds.
EST_MIN=110; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_aba.sh $W/ab/pr72394-44d.spec $W/ab/pr72385-44d.spec "$RUN"
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-080 job=419966 run=cr-UB1-060-aba-72394-72385-1214T1015 start=2026-12-14T10:15:47Z min=91
