# c27 (12-01, AUS) = c20 with DeepSeek-V4.1's own KV records on both legs: --kv-cache-dtype nvfp4_ds_mla = 528 B MXFP8
# sliding-window record + 288 B NVFP4 compressed record, via a file overlay of vllm#57523 backported to 9c1d45c2
# (w/instr/ovl57523/, 5 Python/Triton files; backport.diff = what differs from the image). Not a pure KV-dtype switch:
# nvfp4_ds_mla turns aiter's Triton sparse MLA off, so decode runs vLLM's gfx950 Triton sparse-decode tile and prefill
# gathers the records to bf16 for the sparse prefill kernel (fp8_e4m3 today: aiter reads 512 B per-tensor fp8 rows).
# Expected: compressed KV per token 1280 -> 720 B (3 kv-source layers at ratio 2 + 1 at ratio 1), D/P KV tokens
# +25-35% (read "GPU KV cache size" in decode.log / prefill.log vs c20), UMBP holds as many more tokens, Mooncake/UMBP
# bytes per token drop; attention kernels may get slower (D sparse MLA ~4% of the step, P prefill attention ~6%).
# RULES: FP4 KV. InferenceX's only written KV rule (Kimi K3.1 week-1) allows FP4 only if the native checkpoint ships an
# FP4 KV cache; nvfp4_ds_mla is DeepSeek-V4.1's own record and InferenceX's TileRT GB300 DSV4.1 recipe uses it, but get
# written confirmation for DSV4.1 before scoring. The overlay is an engine patch (PR_REVIEW_CHECKLIST: waiver needed).
# Run GATE=1; P and D must both run it (canonical_kv, same records); fresh UMBP pool (the up step restarts it).
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c20-dfix.sh
_ovl=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr/ovl57523
_sp=/usr/local/lib/python3.12/dist-packages
for _f in vllm/models/deepseek_v4/common/ops/fused_indexer_q.py vllm/models/deepseek_v41/amd/rocm.py \
          vllm/models/deepseek_v41/attention.py vllm/models/deepseek_v41/common/ops/cache_utils.py \
          vllm/v1/attention/ops/rocm_aiter_mla_sparse.py; do
    [[ " ${EXTRA_MOUNTS:-} " == *" $_ovl/$_f:"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_ovl/$_f:$_sp/$_f:ro"
done
P_ARGS_X+=(--kv-cache-dtype nvfp4_ds_mla)
D_ARGS_X+=(--kv-cache-dtype nvfp4_ds_mla)
