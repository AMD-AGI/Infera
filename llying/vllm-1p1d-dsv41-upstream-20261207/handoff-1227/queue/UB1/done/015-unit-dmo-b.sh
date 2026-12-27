# Rerun of the decode MoE combine overlap unit tests (12-14 08:25): 014 on UB2 failed 4 cases of
# test_column_combine_where_moe_combine_takes_fp8 (the fake AITER communicator's should_custom_rs took no dim keyword);
# fixed in the test only, fork llying/exp-dmo-on-44d15cc 6b12ba1b73. Overlay unchanged.
EST_MIN=10; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/prdmo-44d.spec "$RUN-prdmo"
}
# rc=0 node=crsuse2-m2m-v3-080 job=419966 run=cr-UB1-015-unit-dmo-b-1214T0848 start=2026-12-14T08:48:55Z min=1
