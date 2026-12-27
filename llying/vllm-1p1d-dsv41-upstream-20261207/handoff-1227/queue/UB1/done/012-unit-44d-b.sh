# Rerun (12-14 07:41: the first pass lacked tblib in the image; now also ruff on the changed files). Unit tests of #72394 / #72385 / #72388 (exp branches on nightly 44d15cc43) in the nightly image, PR files and control.
EST_MIN=60; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 s
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS bad=0
    for s in pr72394 pr72385 pr72388; do
        AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/$s-44d.spec "$RUN-$s" || bad=$((bad + 1))
    done
    # Every spec failing within 5 min is systematic: pause the queue.
    (( bad == 3 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "all unit passes failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return 0
}
# rc=0 node=crsuse2-m2m-v3-080 job=419966 run=cr-UB1-012-unit-44d-b-1214T0816 start=2026-12-14T08:16:27Z min=3
