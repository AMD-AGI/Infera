# Experiment E10 rerun (12-15 01:15). Same as done/010-aba5-72394-hwq16-cumask.sh. The first try (job 422908, run
# cr-E10-010-aba5-72394-hwq16-cumask-1215T0107) died at start-up: GPUs g0,g1 bind-mounted overlay/diag-72394-v4/
# split_ag_rs.py, which was replaced (mv) at 01:09:14; the module is first imported at the first forward pass (01:14),
# so it failed with ModuleNotFoundError (stale NFS file handle), and pr_aba5.sh stopped pair 2 as well.
# pr_aba5.sh, phase b only (no profiler), workloads prefill1, decode512, prefill1c (seeds 101 / 1 / 104).
# Can a HIP runtime setting keep #72394's gain after decode512?
#   GPUs g0,g1: #72394 alone, diagnostic copy v4, GPU_MAX_HW_QUEUES=16 (ab/diag72394-v4-hwq16-44d.spec): 16 HW queues
#               per priority instead of 4, so the comm stream and the compute stream rarely have to share one;
#   GPUs g2,g3: #72394 alone, diagnostic copy v4, comm stream created with a CU mask of all CUs, which gets its own HW
#               queue (ab/diag72394-v4-cumask-44d.spec).
# Both pairs log queue snapshots every 2048 split calls (LYL_DIAG_QSNAP_EVERY=2048).
EST_MIN=35; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc kq
    # Read-only sampler of each process's GPU queue count (scripts/kfd_queues.sh), every 15 s while the run lasts.
    bash $W/scripts/kfd_queues.sh $W/logs/prab/$RUN-kfdq.txt 15 & kq=$!
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_WORKLOADS="prefill1 decode512 prefill1c" \
        bash $W/scripts/pr_aba5.sh $W/ab/diag72394-v4-hwq16-44d.spec $W/ab/diag72394-v4-cumask-44d.spec "$RUN"
    rc=$?
    kill $kq 2>/dev/null
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-217 job=422930 run=cr-E10-020-aba5-72394-hwq16-cumask-rerun-1215T0140 start=2026-12-15T01:40:28Z min=24
