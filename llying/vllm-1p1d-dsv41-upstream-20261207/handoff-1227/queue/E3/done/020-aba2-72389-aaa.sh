# Experiment E3 (12-14 18:55), pr_aba2.sh: #72389 rerun. First ABA (cr-UB1-080-aba-rope-72389, v3-080): prefill -3.5%
# with A2 vs A1 +0.1%, for a PR that only moves the DSpark draft's MoE (one layer, at most 4096 tokens a call) from a4w4
# back to a8w4. GPUs g0,g1 = #72389 (ab/pr72389-44d.spec, A = the image); GPUs g2,g3 = null control (ab/aaa-44d.spec:
# the image in all three phases), whose b-phase shift is the machine's own. Workloads: prefill1 (decode-free steps),
# prefill, decode, decode512 (no gsm8k: 0.964 vs 0.959 / 0.964 in the first ABA).
EST_MIN=100; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_WORKLOADS="prefill1 prefill decode decode512" \
        bash $W/scripts/pr_aba2.sh $W/ab/pr72389-44d.spec $W/ab/aaa-44d.spec "$RUN"
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-217 job=421389 run=cr-E3-020-aba2-72389-aaa-1214T1933 start=2026-12-14T19:33:05Z min=90
