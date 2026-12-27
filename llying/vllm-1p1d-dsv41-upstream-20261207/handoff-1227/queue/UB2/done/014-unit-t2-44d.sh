# Tier-2 unit tests (12-14 08:00) in nightly 44d15cc43, PR files and control, plus ruff: decode MoE combine overlap
# (llying/exp-dmo-on-44d15cc), fused Q RoPE vLLM side (llying/exp-rope-on-44d15cc + aiter branch files) and its aiter
# side (aiter op_tests: the new fused test and the fp8 kernel tests).
EST_MIN=60; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 s
    pull_image $img || { echo "pull of $img failed"; return 1; }
    local t0=$SECONDS bad=0
    for s in prdmo prrope prrope-aiter; do
        AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/$s-44d.spec "$RUN-$s" || bad=$((bad + 1))
    done
    # Every spec failing within 5 min is systematic: pause the queue.
    (( bad == 3 && SECONDS - t0 < 300 )) && { touch "$Q/PAUSE"; echo "all unit passes failed in $((SECONDS - t0)) s: queue $QUEUE paused"; }
    return 0
}
# rc=0 node=crsuse2-m2m-v3-222 job=419967 run=cr-UB2-014-unit-t2-44d-1214T0811 start=2026-12-14T08:11:05Z min=6
