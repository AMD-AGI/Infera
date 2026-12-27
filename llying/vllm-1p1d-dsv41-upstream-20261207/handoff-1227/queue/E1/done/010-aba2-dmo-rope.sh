# Experiment E1 (12-14 18:40), pr_aba2.sh: GPUs g0,g1 = decode overlap study (ab/dmo-recipe-44d.spec: both
# configurations with #72385 + #72389, capture size 2304, max-num-seqs 512); GPUs g2,g3 = fused Q RoPE rerun with
# decode-free prefill steps (ab/prrope-p-44d.spec). Workloads: prefill1 (rope), decode / decode512 (repeat the first
# dmo ABA's), dwave720 (decode at the recipe decode's batch).
EST_MIN=100; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_WORKLOADS="prefill1 decode decode512 dwave720" \
        bash $W/scripts/pr_aba2.sh $W/ab/dmo-recipe-44d.spec $W/ab/prrope-p-44d.spec "$RUN"
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-186 job=421388 run=cr-E1-010-aba2-dmo-rope-1214T1846 start=2026-12-14T18:46:12Z min=71
