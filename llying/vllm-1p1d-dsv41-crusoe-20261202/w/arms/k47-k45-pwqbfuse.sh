# k47 (12-05, crusoe) = k45 + prefill wq_b GEMM writes the attention's fp8 q (instr/p_wqb_fuse.py; analysis/p-wqb-fusion.zh-CN.md).
# k95 P trace (32k full step, 20 full layers): wq_b FlyDSL mxpsh 1.38 ms/layer writes q [32768, 32768] bf16 (2 GiB), the
# k02 Gluon sparse MLA (Q_RAW) reads it and does RoPE + e4m3 itself (2.4 ms/layer; Q_RAW ~+0.2-0.3 ms at 32k vs the
# native fp8-q kernel). Here the GEMM epilogue (vendored aiter 0.1.29 mxscale_preshuffle.py + "q8rope" epilogue,
# instr/vendor/flydsl-mxpsh-q8rope, mounted at /opt/vpd/, NOT over the image's aiter) does bf16 rounding -> RoPE ->
# * q_scale_inv -> e4m3 and writes fp8 q (1 GiB); KV-only insert as k02; attention = the image's native fp8-q kernel.
# Expected P -0.25..-0.5 ms/layer -> -5..-10 ms per 32k step (unit-test basis; engine realization ~0.7-1.0).
# PREREQUISITE: scripts/p_wqb_fuse_test.sh must PASS on this image (B: nope codes exact, RoPE <= 1e-4 one step; D: layer
# output vs stock; E: "saves ... us/layer" > 0 at N 32768 for the chosen pack). Set WQB_PACK to the faster passing pack.
# NUMERICS: q codes equal the stock (pre-k02) fp8 q except rare RoPE-column 1-step codes; vs k39/k45 (k02 raw-q kernel)
# same class -> GATE=1 forced.
# Check prefill.log on both DP ranks: "[p_wqb_fuse] patched ... (over p_smla_rope ...)", "compiled the q8rope wq_b GEMM
# ... in the profile run", "q8rope wq_b GEMM from /opt/vpd/flydsl-mxpsh-q8rope", "fused wq_b call 1: qr (N, 1280) -> fp8
# q (N, 32768)"; NO "not usable", "failed", or "keeps the bf16 q (...)" lines other than "small" / "no metadata".
# Judge (same node as the k45 head): steplog-p full-step fit (@ctx) vs k45 (target <= -4 ms/32k step), P tok/s, TTFT,
# throughput at the current peak concurrency. Needs DMOE_A4_TAG (see k38). Knobs: WQB_PACK (0), WQB_MIN (2048).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k45-k43-pshexpwin.sh
_p=0; for _e in "${P_ENV_X[@]}"; do [[ $_e == VPD_P_SMLA_ROPE=1 ]] && _p=1; done
((_p)) || { echo "k47: parent P_ENV_X lacks VPD_P_SMLA_ROPE=1 (p_wqb_fuse is tested on top of k02)" >&2; exit 1; }
_d=(); for _e in "${P_ENV_X[@]}"; do [[ $_e == VPD_P_WQB_FUSE*=* ]] || _d+=("$_e"); done; P_ENV_X=("${_d[@]}")
P_ENV_X+=(VPD_P_WQB_FUSE=1 VPD_P_WQB_FUSE_PACK=${WQB_PACK:-0} VPD_P_WQB_FUSE_MIN_TOKENS=${WQB_MIN:-2048})
[[ " ${EXTRA_INSTR:-} " == *" p_wqb_fuse "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} p_wqb_fuse"
export EXTRA_INSTR
_V=/shared_nfs/liyingli/vllm-pd-dpsk/w/instr/vendor/flydsl-mxpsh-q8rope
[[ " ${EXTRA_MOUNTS:-} " == *"flydsl-mxpsh-q8rope"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_V:/opt/vpd/flydsl-mxpsh-q8rope:ro"
export EXTRA_MOUNTS
if [[ ${GATE:-1} != 1 ]]; then
    echo "k47: numerics change (prefill q path: fused wq_b RoPE / e4m3, native fp8-q attention) -> forcing GATE=1 (was GATE=$GATE)" >&2
    GATE=1
fi
