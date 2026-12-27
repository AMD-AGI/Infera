# Experiment E6 (12-14 23:00), pr_aba5.sh, phase b only: GPU timelines of #72394's split prefill steps before and after a
# decode workload. cr-E5 (v3-200 GPUs 4,5): prefill1 +20.7%, prefill1b +21.6%, decode512, then prefill1c -0.9%; the
# caching allocator made no retries and no new device allocations, and no MoE kernel choice changed, so the trace has to
# show what changed (collectives no longer overlapping the experts, or slower kernels). GPUs g0,g1 = #72394 alone
# (ab/diag72394-v2-44d.spec); GPUs g2,g3 = the image (ab/aaa-44d.spec, its b = no file, no switch), same workloads.
# Workloads: prefill1 and prefill1c (seeds 101 / 104, throughput, as in cr-E5) each followed by a 512-prompt copy
# (prefill1p / prefill1cp, seeds 105 / 106) during which both servers record 3 engine steps; decode512 between them.
# Profiling needs rocprofiler registered (no ROCPROFILER_REGISTER_ENABLED=0) and then the classic HIP graph executor:
# the throughput numbers of this run say whether the effect survives that change.
EST_MIN=45; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_PROFILE=1 \
        ABA_WORKLOADS="prefill1 prefill1p decode512 prefill1c prefill1cp" \
        bash $W/scripts/pr_aba5.sh $W/ab/diag72394-v2-44d.spec $W/ab/aaa-44d.spec "$RUN"
    rc=$?
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-200 job=422522 run=cr-E6-010-aba5-72394-profile-1214T2324 start=2026-12-14T23:24:04Z min=28
