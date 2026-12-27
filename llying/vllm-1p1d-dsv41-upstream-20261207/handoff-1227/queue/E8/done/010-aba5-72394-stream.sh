# Experiment E8 (12-14 23:43), pr_aba5.sh, phase b only (no profiler): #72394 alone with diagnostic copy v3, workloads
# prefill1, decode512, prefill1c (seeds 101 / 1 / 104):
#   GPUs g0,g1: LYL_DIAG_COMM_STREAM=new (the comm stream is a HIP stream outside PyTorch's stream pool);
#   GPUs g2,g3: switches off (control: the effect should repeat; v3 logs the compute and comm stream handles and the
#   thread at every 2048th split call, before and after decode512).
EST_MIN=35; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS rc kq
    # Read-only sampler of each process's GPU queue count (scripts/kfd_queues.sh), every 15 s while the run lasts.
    bash $W/scripts/kfd_queues.sh $W/logs/prab/$RUN-kfdq.txt 15 & kq=$!
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" ABA_PHASES=b ABA_WORKLOADS="prefill1 decode512 prefill1c" \
        bash $W/scripts/pr_aba5.sh $W/ab/diag72394-v3-newstream-44d.spec $W/ab/diag72394-v3-44d.spec "$RUN"
    rc=$?
    kill $kq 2>/dev/null
    # A failure within 5 min is systematic (12-14 07:26: docker-authz refused every round in seconds): pause the queue.
    (( rc != 0 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-200 job=422807 run=cr-E8-010-aba5-72394-stream-1215T0105 start=2026-12-15T01:05:50Z min=22
