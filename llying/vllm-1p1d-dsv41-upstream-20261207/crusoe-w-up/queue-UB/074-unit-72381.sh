# #72381 unit test + ruff (12-14 10:55): fork llying/exp-72381-on-44d15cc 3ee4f6f4c3 (PR head + main 44d15cc43),
# tests/utils_/test_torch_utils.py with the PR's files, then on the image as shipped (control).
EST_MIN=10; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/pr72381-44d.spec "$RUN-pr72381"
}
