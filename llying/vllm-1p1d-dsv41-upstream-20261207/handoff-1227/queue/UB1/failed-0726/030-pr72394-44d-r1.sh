# pr_ab5.sh round 1 of pr72394-44d (SWAP=0: main arm on the job's first two GPUs).
EST_MIN=100; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_ab5.sh $W/ab/pr72394-44d.spec "$RUN" 0
}
# rc=1 node=crsuse2-m2m-v3-031 job=419883 run=cr-UB1-030-pr72394-44d-r1-1214T0727 start=2026-12-14T07:27:34Z min=0
