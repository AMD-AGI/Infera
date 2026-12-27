# pr_ab5.sh round 2 of aal-44d (SWAP=1: PR arm on the job's first two GPUs).
EST_MIN=100; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_ab5.sh $W/ab/aal-44d.spec "$RUN" 1
}
# rc=1 node=crsuse2-m2m-v3-136 job=419884 run=cr-UB2-020-aal-44d-r2-1214T0725 start=2026-12-14T07:25:55Z min=0
