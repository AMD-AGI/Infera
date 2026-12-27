# Unit tests of #72394 / #72385 / #72388 (exp branches on nightly 44d15cc43) in the nightly image, PR files and control.
EST_MIN=60; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 s
    pull_image $img || { echo "pull of $img failed"; return 1; }
    for s in pr72394 pr72385 pr72388; do
        AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/$s-44d.spec "$RUN-$s"
    done
}
# rc=0 node=crsuse2-m2m-v3-031 job=419883 run=cr-UB1-010-unit-44d-1214T0726 start=2026-12-14T07:26:27Z min=1
