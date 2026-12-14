# #72384 unit tests + ruff (12-14 10:55): fork llying/exp-72384-on-44d15cc 3a56908f7e (PR head + NUMA node cached +
# staging pool slots pinned + main 44d15cc43), test_uva.py and test_engram_dp_shard.py with the PR's files, then on
# the image as shipped (control).
EST_MIN=15; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/pr72384-44d.spec "$RUN-pr72384"
}
