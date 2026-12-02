# k04 (12-02, crusoe) = c30 + prefill Engram host-row prefetch (instr/p_engram_prefetch.py = vllm#64500, open, CUDA-only
# upstream, ported to ROCm; analysis/p-engram-prefetch.zh-CN.md, vllm-feature-survey #10). Prefill only (P_ENV_X): on
# steps of >= 2048 tokens a worker thread per P rank copies the GPU-computed Engram hashes to the host, gathers the 2 x
# 393,216 rows (2 x 104 MB at 16,384 tokens) from the HIP VMM host tables with 8 Numba threads on the GPU's NUMA node,
# and uploads them in 2048-token chunks to a GPU staging slot. Layer 1's lookup keeps the image's side-stream schedule
# but reads every chunk that has landed from HBM; layer 14 looks up at use, from HBM (~0.2 ms). Bit-exact (GATE=1 only
# because the P worker gains a thread + streams). Costs per P rank: 0.42 GB GPU memory (~0.45% of P KV), 0.43 GB HIP
# VMM host memory, ~8 cores for ~5 ms per layer-step.
# Expected: healthy node (Engram lookup 3.5-6.8 ms/call, already hidden behind decoder layer 0 on its side stream):
# -0.5..-2 ms of the ~260 ms P full step (<1%, inside run-to-run noise); degraded node (fragmented VMM host memory,
# 14-70 ms/call; d01/d03/d04/d05 in LOG): P full step -30..-70 ms (-10..-20%). Run as a same-node pair with c30.
# PREREQUISITE: scripts/p_engram_prefetch_test.sh must PASS on this image (bit-exact vs the image's lookup; read its
# D section: CPU gather GB/s from the VMM table, upload GB/s, step-emulation saving; pick THREADS there).
# Check prefill.log on BOTH DP ranks: "[p_engram_prefetch] patched vllm.models.deepseek_v41.common.engram.Engram...";
# "Engram layer 0 registered: early (side stream at forward start) schedule ... (vmm); worker numba x8 on NUMA node N"
# and "Engram layer 1 registered: at use (inline) ..."; counter lines every 500 steps: "prefetched" ~ all full steps,
# "busy" ~0, "kernel rows: L0 x% staged ..., L1 ~100% staged", "prefault 2 layers", "ok". NOT expected: "NOT patched"
# (image != snapshot), "keeps the image's lookup (...)", "prefetch off", "Numba unavailable", "HIP VMM host staging
# unavailable". Compare the P full-step fit (steplog-p @0.5 Mtok), P cadence at 16,384 tokens, TTFT p50/p90 with c30.
PARENT=${PARENT:-/shared_nfs/liyingli/vllm-pd-dpsk/w/arms/c30-dmnbt-np.sh}
source "$PARENT"
[[ " ${EXTRA_INSTR:-} " == *" p_engram_prefetch "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} p_engram_prefetch"
P_ENV_X+=(VPD_P_ENGRAM_PREFETCH=1 VPD_P_ENGRAM_PREFETCH_THREADS=${PEP_THREADS:-8})
