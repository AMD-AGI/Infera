# pr_aba.sh (12-14 10:55): same-GPU ABA, one per pair of GPUs: GPUs g0,g1 #72384 (A = the image, B with
# VLLM_ROCM_UVA_HIP_VMM=1), GPUs g2,g3 #72381 (A = the image, B with VLLM_AUX_STREAM_HIGH_PRIORITY=1).
EST_MIN=110; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_aba.sh $W/ab/pr72384-44d.spec $W/ab/pr72381-44d.spec "$RUN"
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-222 job=419967 run=cr-UB2-080-aba-72384-72381-1214T1146 start=2026-12-14T11:46:16Z min=91
