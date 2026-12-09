# k62c (12-09, crusoe) = k62b + zero-copy p2p combine (VPD_D_MORI_P2P=1: expert output written into MoRI's registered
# combine buffer, combine with use_external_inp_buf=0 -> _p2p PULL; bounded write-back copy). Unit test: comm unchanged
# vs PUSH, MoE layer at 1024 tok/rank 1166 -> 1106 us (the bounded copy replaces the 8192-row full copy).
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k62b-k61-morifp4.sh
D_ENV_X+=(VPD_D_MORI_P2P=1)
