# #72389 unit test + ruff (12-14 10:25): fork llying/exp-72389-on-44d15cc 523e443e8b (PR head + env doc + main 44d15cc43),
# test_aiter_moe_a4w4_dsv4_target_model_only with the PR's files, then on the image as shipped (control).
EST_MIN=10; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/pr72389-44d.spec "$RUN-pr72389"
}
# rc=0 node=crsuse2-m2m-v3-222 job=419967 run=cr-UB2-070-unit-72389-1214T1141 start=2026-12-14T11:41:34Z min=0
