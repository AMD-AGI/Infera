# T4R 002 (12-16 03:4x): decode MoE overlap PR check before opening it (user 03:3x: open the Draft once this passes).
# Same as UB1 015 (12-14): scripts/pr_unit.sh with ab/prdmo-44d.spec = unit tests pr / control + ruff 0.17.2 on the PR's
# files, now with the tests of the final commit 1ce87287e1 (same tree as the fork PR branch 7b5aab8276). 015's lint
# failed ruff format on the test file; 1ce87287e1 fixed it after that run. The spec's overlay = the final tree's 11
# vllm files (vllm/ unchanged since b67787e3c0; checked 03:4x). Also logs the image's Python version (vLLM asks >= 3.14.4 for performance claims). Not a round; a failure does not pause the queue.
EST_MIN=15; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 S=/shared_nfs/liyingli/vllm-pd-dpsk/src/up/dev/dmo
    [[ $(git -C $S rev-parse --short=10 HEAD) == 1ce87287e1 ]] && git -C $S diff --quiet HEAD \
        || { echo "$(ts) psingle-unit $RUN: FAIL: dmo worktree is not a clean 1ce87287e1" | tee -a $W/logs/summary.log; return 1; }
    pull_image $img || { echo "pull of $img failed"; return 1; }
    echo "$(ts) psingle-unit $RUN: $img python $(docker run --rm --entrypoint python3 $img -VV 2>&1 | head -1)" | tee -a $W/logs/summary.log
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/prdmo-44d.spec "$RUN-prdmo"
}
# rc=0 node=crsuse2-m2m-v3-020 job=427181 run=cr-T4R-002-unit-lint-dmo-1216T0803 start=2026-12-16T08:03:36Z min=2
