# pr_aba.sh (12-14 10:55): same-GPU ABA, one per pair of GPUs: GPUs g0,g1 fused Q RoPE (A = the image, B = vLLM
# 8f663b8dbd + aiter cee731e16, MIN_TOKENS 2048), GPUs g2,g3 #72389 (A = the image, B = the PR: a4w4 for the target
# model only, the DSpark draft's MoE stays a8w4).
EST_MIN=110; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_aba.sh $W/ab/prrope-aba-44d.spec $W/ab/pr72389-44d.spec "$RUN"
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-080 job=419966 run=cr-UB1-080-aba-rope-72389-1214T1150 start=2026-12-14T11:50:52Z min=92
