# k49 (12-06, crusoe) = k45 + upstream aiter HIP Mega-MHC (instr/mhc_upstream.py; analysis/mhc-upstream-backport.zh-CN.md,
# option #3 of analysis/mhc-speedup.zh-CN.md). aiter ca48ac13 mega_mhc.cu (#7818 large-M ping-pong post tiles, #8694 fix of
# the gfx950 packed-FP32 op_sel hazard -- lanes 48..63 drop a stream term of the collapse while another wave on the SIMD runs
# MFMA, i.e. our aux-stream GEMMs -- plus post192 / mid768 / faster split-K finish, #8663 mid256, #8840 small_m) built by the
# image's aiter JIT as module_vpd_mega_mhc_up_h5120 next to the stock module; aiter.ops.mega_mhc.mega_mhc is wrapped (P and D,
# every seam: post bf16 / mxfp8, Engram + layer-0 no-post, aux overlap gates, scratch warm-up). Any build / load / call error
# -> stock for that process. Expected (unit-test basis, CHECK scripts/mhc_upstream_test.sh "RESULT step" lines): P -1.5..-2.5
# ms per 32k step (large post -7%), D ~0 (mid2048 ~1%); main value = removes the silent wrong-layer-input hazard.
# PREREQUISITE: GPU=<i> bash scripts/mhc_upstream_test.sh <name> must PASS on this image: it writes
# instr/vendor/mega-mhc-upstream/prebuilt/{module_vpd_mega_mhc_up_h5120.so,.vpd.json,PASS.json}; the engine then loads the
# prebuilt .so (no 10+ min JIT build per container; VPD_MHC_UPSTREAM_JIT=0 so a stamp mismatch falls back to stock instead).
# NUMERICS: expected bit-identical to stock on a quiet GPU (the test measures it), different only where the hazard fires ->
# GATE=1 forced. Check prefill.log / decode.log on every DP rank: "[mhc_upstream] pid ...: patched aiter.ops.mega_mhc.mega_mhc",
# "upstream Mega-MHC module_vpd_mega_mhc_up_h5120 ... [prebuilt]", "first upstream call variant=large ... T=32768" (P) /
# "variant=mid2048" or "mid1024" (D); NO "unavailable", "call failed" lines. Judge (same node as the k45 head): steplog-p
# full-step fit (target <= -1.5 ms/32k step), throughput at the current peak concurrency, gsm8k. Needs DMOE_A4_TAG (k38).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k45-k43-pshexpwin.sh
_V=/shared_nfs/liyingli/vllm-pd-dpsk/w/instr/vendor/mega-mhc-upstream
if [[ ! -s $_V/prebuilt/PASS.json || ! -s $_V/prebuilt/module_vpd_mega_mhc_up_h5120.so ]]; then
    echo "k49: no $_V/prebuilt/PASS.json + .so -- run GPU=<i> bash scripts/mhc_upstream_test.sh <name> on this image first" >&2
    exit 1
fi
_d=(); for _e in "${P_ENV_X[@]}"; do [[ $_e == VPD_MHC_UPSTREAM*=* ]] || _d+=("$_e"); done; P_ENV_X=("${_d[@]}")
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == VPD_MHC_UPSTREAM*=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
P_ENV_X+=(VPD_MHC_UPSTREAM=1 VPD_MHC_UPSTREAM_JIT=${MHCUP_JIT:-0} VPD_MHC_UPSTREAM_DIR=/opt/vpd/mega-mhc-upstream)
D_ENV_X+=(VPD_MHC_UPSTREAM=1 VPD_MHC_UPSTREAM_JIT=${MHCUP_JIT:-0} VPD_MHC_UPSTREAM_DIR=/opt/vpd/mega-mhc-upstream)
[[ " ${EXTRA_INSTR:-} " == *" mhc_upstream "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} mhc_upstream"
export EXTRA_INSTR
[[ " ${EXTRA_MOUNTS:-} " == *"mega-mhc-upstream"* ]] || EXTRA_MOUNTS="${EXTRA_MOUNTS:-} $_V:/opt/vpd/mega-mhc-upstream:ro"
export EXTRA_MOUNTS
if [[ ${GATE:-1} != 1 ]]; then
    echo "k49: numerics change (upstream Mega-MHC kernels on every mHC seam) -> forcing GATE=1 (was GATE=$GATE)" >&2
fi
GATE=1
