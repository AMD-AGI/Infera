# k03 (12-02, crusoe) = c30 + UMBP touch of GPU prefix hits (instr/umbp_touch_gpu_hits.py = vllm#70776; AUS c26 was on
# the older c20 base and never ran). Admitted requests' GPU-hit blocks are touched in the UMBP pool so prefixes the GPU
# keeps serving do not age out of the pool first. Needs MORI UMBPClient.batch_touch: the first start prints
# "[umbp_touch] pid .. mori <ver>: batch_touch=.."; if missing the option disables itself ("... disabled") and k03 is
# void (the gate round is the probe). Expect: P local_compute share 3.7% -> lower, TTFT p50 lower; check
# prompt_tokens_by_source, "[umbp_touch] .. sent / moved" counters, no extra "batch_exists got no reply" warnings.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/c30-dmnbt-np.sh
[[ " ${EXTRA_INSTR:-} " == *" umbp_touch_gpu_hits "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} umbp_touch_gpu_hits"
P_ENV_X+=(VPD_UMBP_TOUCH=1)
((${TOUCH_VIA_LOOKUP:-0})) && P_ENV_X+=(VPD_UMBP_TOUCH_VIA_LOOKUP=1)
