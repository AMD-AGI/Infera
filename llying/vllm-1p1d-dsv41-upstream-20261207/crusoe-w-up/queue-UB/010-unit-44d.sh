# Unit tests of #72394 / #72385 / #72388 (exp branches on nightly 44d15cc43) in the nightly image, PR files and control.
EST_MIN=60; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 s
    pull_image $img || { echo "pull of $img failed"; return 1; }
    for s in pr72394 pr72385 pr72388; do
        AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/$s-44d.spec "$RUN-$s"
    done
}
