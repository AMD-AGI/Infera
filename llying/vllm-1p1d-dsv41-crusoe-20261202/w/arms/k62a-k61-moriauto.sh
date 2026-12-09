# k62a (12-08, crusoe) = k61 + MORI_EP_LAUNCH_CONFIG_MODE=AUTO: MoRI EP dispatch/combine block/warp geometry from mori's
# shipped tuning tables (gfx950_mi355x_IntraNode_ep2_*.json) instead of vLLM's hard-coded block_num 80 x warp 16
# (all2all.py _make_all2all_kwargs). Env only (ships as-is). k98: MoRI comm = 14.9 ms/step (dispatch bf16 6.8 + combine
# bf16_nop2p 8.1). Tables have combine bf16 rules (hidden 7168, nearest match) but no bf16 dispatch rule -> mostly combine.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k61-k60-a4w4ep.sh
D_ENV_X+=(MORI_EP_LAUNCH_CONFIG_MODE=AUTO)
