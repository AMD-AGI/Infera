# vllm#72385: the collective-time table of the PR description, re-measured with the fork's fixed code 938ddf9691
# (12-15 02:48): scripts/pr_bench_72385.sh on the job's first two GPUs, the description's script run twice.
EST_MIN=20; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    bash $W/scripts/pr_bench_72385.sh "$RUN" "$PREFILL_GPUS"
}
# rc=0 node=crsuse2-m2m-v3-137 job=423211 run=cr-E16-010-bench-72385-1215T0345 start=2026-12-15T03:45:41Z min=2
