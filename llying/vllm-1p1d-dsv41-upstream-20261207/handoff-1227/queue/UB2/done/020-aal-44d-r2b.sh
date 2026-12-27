# Rerun 12-14 08:00 (the PR arm now with a PID offset; 07:44 / 07:46 it died in ncclCommInitRank). pr_ab5.sh round 2 of aal-44d (SWAP=1: PR arm on the job's first two GPUs).
EST_MIN=100; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_ab5.sh $W/ab/aal-44d.spec "$RUN" 1
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-222 job=419967 run=cr-UB2-020-aal-44d-r2b-1214T0817 start=2026-12-14T08:17:32Z min=29
