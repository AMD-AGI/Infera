# Experiment E4 (12-14 20:15), pr_aba3.sh: exact repeat of the first ABAs' prefill / decode / decode512 (seed 1, same
# order, prefill first: no prefix-cache hits), then prefill1 with its own seed. GPUs g0,g1 = #72394 with the diagnostic
# split_ag_rs.py (ab/diag72394-44d.spec): the first ABA (v3-080) gave prefill -5.1%, but E2 (v3-200) gave prefill1
# +19.9% and a prefill run after prefill1 (26% prefix-cache hits) +21.0%, with the plain stream and the layers split.
# GPUs g2,g3 = #72389 (ab/pr72389-44d.spec): the first ABA's prefill -3.5% is not repeated by E3, whose prefill runs
# after prefill1 (same prefix-cache hits).
EST_MIN=95; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_WORKLOADS="prefill decode decode512 prefill1" \
        bash $W/scripts/pr_aba3.sh $W/ab/diag72394-44d.spec $W/ab/pr72389-44d.spec "$RUN"
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-200 job=421770 run=cr-E4-010-aba3-72394diag-72389-1214T2008 start=2026-12-14T20:08:04Z min=95
