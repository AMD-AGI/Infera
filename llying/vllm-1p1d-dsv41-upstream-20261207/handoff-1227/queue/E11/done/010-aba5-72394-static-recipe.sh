# Experiment E11 (12-15 01:07), pr_aba5.sh, phase b only (no profiler), workloads prefill1, prefill1b, decode512,
# prefill1c (seeds 101 / 103 / 1 / 104):
#   GPUs g0,g1: #72394 alone, diagnostic copy v4, DEBUG_HIP_DYNAMIC_QUEUES=0 (ab/diag72394-v4-static-44d.spec): every
#               stream keeps the HW queue it got at creation instead of giving it back when idle;
#   GPUs g2,g3: #72394 in the recipe's prefill setting, diagnostic copy v4 (ab/diag72394-recipe-v4-44d.spec): it lost the
#               gain from its second workload on in cr-E2 / cr-E5; prefill1b shows that loss before any decode.
# Both pairs log queue snapshots every 2048 split calls (LYL_DIAG_QSNAP_EVERY=2048).
EST_MIN=40; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc kq
    # Read-only sampler of each process's GPU queue count (scripts/kfd_queues.sh), every 15 s while the run lasts.
    bash $W/scripts/kfd_queues.sh $W/logs/prab/$RUN-kfdq.txt 15 & kq=$!
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_WORKLOADS="prefill1 prefill1b decode512 prefill1c" \
        bash $W/scripts/pr_aba5.sh $W/ab/diag72394-v4-static-44d.spec $W/ab/diag72394-recipe-v4-44d.spec "$RUN"
    rc=$?
    kill $kq 2>/dev/null
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-217 job=422909 run=cr-E11-010-aba5-72394-static-recipe-1215T0114 start=2026-12-15T01:14:44Z min=25
