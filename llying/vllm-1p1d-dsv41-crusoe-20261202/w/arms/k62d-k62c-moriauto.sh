# k62d (12-09, crusoe) = k62c + MORI_EP_LAUNCH_CONFIG_MODE=AUTO (MoRI's shipped gfx950_mi355x IntraNode ep2 launch tables
# instead of vLLM's fixed block_num 80 x warp 16; env only). Stacked on the current best DEP2 decode (k62c).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k62c-k62b-morip2p.sh
D_ENV_X+=(MORI_EP_LAUNCH_CONFIG_MODE=AUTO)
