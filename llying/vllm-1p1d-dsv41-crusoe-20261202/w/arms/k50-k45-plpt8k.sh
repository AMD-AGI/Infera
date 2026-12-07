# k50 (12-07, crusoe) = k45 + prefill --long-prefill-token-threshold 8192 (from AMD's InferenceX DEP8 recipe, PR #5195;
# analysis/inferencex-mi355x-diff.zh-CN.md item 3): caps how many tokens of one long prompt a prefill step schedules, so short
# turns are not stuck behind long chunked prefills -> lower mean TTFT in the closed loop. Config only; numerics unchanged.
# Needs DMOE_A4_TAG; GATE forced by k38.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k45-k43-pshexpwin.sh
P_ARGS_X+=(--long-prefill-token-threshold 8192)
