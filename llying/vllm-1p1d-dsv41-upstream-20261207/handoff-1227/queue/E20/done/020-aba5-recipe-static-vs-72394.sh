# Experiment E20 (12-15 17:5x): E13/020 again, third round on the node (after 005 and 010; E13 was its job's first round).
# Body unchanged from queue/E13/done/020-aba5-recipe-static-vs-72394.sh; its header follows.
# Experiment E13 (12-15 01:45; replaces queue-replaced/E13/010-aba5-72394-static-repeat.sh, which put the baselines on
# another job and so another machine than the runs they are baselines for). pr_aba5.sh, phase b only (no profiler),
# workloads prefill1, prefill1b, decode512, prefill1c (seeds 101 / 103 / 1 / 104), both pairs in the recipe's prefill
# setting (MXFP4 dispatch + FP8 combine, --long-prefill-token-threshold 8192) with DEBUG_HIP_DYNAMIC_QUEUES=0:
#   GPUs g0,g1: without #72394 (ab/recipeA-static-44d.spec): the baseline, same machine, same time;
#   GPUs g2,g3: with #72394, diagnostic copy v4 (ab/diag72394-recipe-v4-static-44d.spec); in cr-E11 pair 2 (dynamic
#               queues) its RCCL and expert kernels shared one HW queue in every snapshot.
# Pair 2 logs queue snapshots every 2048 split calls (LYL_DIAG_QSNAP_EVERY=2048).
EST_MIN=40; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc kq
    # Read-only sampler of each process's GPU queue count (scripts/kfd_queues.sh), every 15 s while the run lasts.
    bash $W/scripts/kfd_queues.sh $W/logs/prab/$RUN-kfdq.txt 15 & kq=$!
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_WORKLOADS="prefill1 prefill1b decode512 prefill1c" \
        bash $W/scripts/pr_aba5.sh $W/ab/recipeA-static-44d.spec $W/ab/diag72394-recipe-v4-static-44d.spec "$RUN"
    rc=$?
    kill $kq 2>/dev/null
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-225 job=425795 run=cr-E20-020-aba5-recipe-static-vs-72394-1215T1832 start=2026-12-15T18:32:25Z min=24
