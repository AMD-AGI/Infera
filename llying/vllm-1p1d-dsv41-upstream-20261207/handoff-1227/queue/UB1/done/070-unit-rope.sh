# Fused Q RoPE unit tests (12-14 10:55), aiter at cee731e16 (overlay prrope-44d/aiter/pr-cee731e16):
# 1. aiter's test_sparse_mla.py from the branch (-k "fused_q_rope or fp8 or q_scale") with the branch's two files,
# 2. the vLLM fused Q RoPE tests + ruff with vLLM 8f663b8dbd and the same aiter files;
# each then on the image as shipped (control).
EST_MIN=25; export EST_MIN
entry_main() {
    local img=vllm/vllm-openai-rocm:nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8 rc=0
    pull_image $img || { echo "pull of $img failed"; return 1; }
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/prrope-aiter-44d-b.spec "$RUN-aiter" || rc=1
    AB_GPUS="$PREFILL_GPUS,$DECODE_GPUS" bash $W/scripts/pr_unit.sh $W/ab/prrope-aba-44d.spec "$RUN-vllm" || rc=1
    return $rc
}
# rc=0 node=crsuse2-m2m-v3-080 job=419966 run=cr-UB1-070-unit-rope-1214T1147 start=2026-12-14T11:47:30Z min=3
