# c26 (12-01, AUS) = c20 + UMBP touch of GPU prefix hits (instr/umbp_touch_gpu_hits.py, vllm#70776 backported):
# admitted requests' GPU-hit blocks are touched in the pool (tail first, 5 s dedup, one call in flight) so prefixes the
# GPU keeps serving are not the pool's next eviction victims. Needs MORI UMBPClient.batch_touch; the image's MORI
# (v1.2.3.post1) very likely lacks it -> the option disables itself with "[umbp_touch] ... disabled". The first run also
# prints "[umbp_touch] pid .. mori <ver>: batch_touch=.. batch_touch_and_check=.. copy_mode=.." -- run it even just as
# the probe (c25 low-priority copies and vllm#70360 need the same answer). TOUCH_VIA_LOOKUP=1 touches with batch_exists
# instead (works only if this MORI's lookup renews recency, ROCm/mori#791 behaviour; verify with pool counters first).
# Compare with c20: P local_compute share (prompt_tokens_by_source), UMBP hit share, "[umbp_touch] .. sent / moved".
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/c20-dfix.sh
[[ " ${EXTRA_INSTR:-} " == *" umbp_touch_gpu_hits "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} umbp_touch_gpu_hits"
P_ENV_X+=(VPD_UMBP_TOUCH=1)
((${TOUCH_VIA_LOOKUP:-0})) && P_ENV_X+=(VPD_UMBP_TOUCH_VIA_LOOKUP=1)
