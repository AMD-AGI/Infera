# #72389 unit test + ruff, second run (12-14 18:55): fork llying/exp-72389-on-44d15cc 31cb515a80 = 523e443e8b + the
# test no longer calls rocm_aiter_ops.fused_moe_supports_quant_dtype_a() (not on main 44d: AttributeError in both passes
# of cr-UB2-070-unit-72389). Test-only change: the overlay (envs.py, config.py) is unchanged.
EST_MIN=10; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8
    pull_image $img || { echo "pull of $img failed"; return 1; }
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/pr72389-44d.spec "$RUN-pr72389"
}
# rc=0 node=crsuse2-m2m-v3-217 job=421389 run=cr-E3-010-unit-72389-b-1214T1931 start=2026-12-14T19:31:46Z min=1
