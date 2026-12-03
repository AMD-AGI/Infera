# k02 (12-02, crusoe) = c30 + prefill sparse MLA applies Q's RoPE + fp8 cast itself (instr/p_smla_rope.py = vllm#67800,
# open; kernel = ROCm/aiter#7997, open, vendored in instr/vendor/aiter7997-b7c8a1cc and mounted at /opt/vpd/, NOT over
# the image's aiter; analysis/p-smla-rope.zh-CN.md, vllm-feature-survey #6). Prefill only (P_ENV_X): on steps of
# >= 2048 tokens the full-Q pass of fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert becomes a KV-only insert
# and the gfx950 Gluon sparse MLA kernel reads the raw bf16 q. PR: 355-422 us/layer at 32K tokens/rank -> expect
# ~0.18-0.21 ms/layer x 43 = ~8-9 ms off a 16,384-token full P step (~271 ms, ~3%); end to end mostly TTFT, the
# c896 throughput is decode-bound (+0.3-1% at best). Numerics: not bit-exact (~1e-8 of q codes one e4m3 step away) ->
# GATE=1 (gsm8k).
# PREREQUISITE: scripts/p_smla_rope_test.sh must PASS on this image (fused vs two-step numerics, KV cache bit-identical,
# fallback, timing). Check prefill.log for, on both DP ranks: "[p_smla_rope] patched ...", "fused Q RoPE sparse_mla_fwd
# from vendored /opt/vpd/aiter7997-b7c8a1cc" and "fused Q RoPE sparse MLA call 1: q (N, 64, 512), extra list ..., MXFP8
# out True"; NO "not usable", "failed" or "keeps the separate Q pass (...)" lines other than "no metadata" from the
# profile run. Compare the P full-step fit (@0.5 Mtok) with the c30 parent (steplog-p), P cadence at 16,384 tokens,
# TTFT; first big step per worker pays the Gluon compile (seconds).
PARENT=${PARENT:-/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c30-dmnbt-np.sh}
source "$PARENT"
[[ " ${EXTRA_INSTR:-} " == *" p_smla_rope "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} p_smla_rope"
_V=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/instr/vendor/aiter7997-b7c8a1cc
[[ " ${EXTRA_MOUNTS:-} " == *"aiter7997"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_V:/opt/vpd/aiter7997-b7c8a1cc:ro"
P_ENV_X+=(VPD_P_SMLA_ROPE=1)
