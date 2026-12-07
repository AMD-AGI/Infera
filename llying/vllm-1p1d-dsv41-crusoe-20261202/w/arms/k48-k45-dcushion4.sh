# k48 (12-05, crusoe) = k45 with the decode allocator cushion 6 -> 4 GiB (instr/d_alloc_cushion, k23) and decode GMU 0.945 -> 0.95:
# D KV binds at ~395 running req/rank (k39 breakdown); +~2 GiB cushion + 1.44 GiB GMU -> D KV ~+3%. k23's cushion sizing was
# ~5.4 GiB needed at the 2,048-row max of S=512, k=3; with k=2 rows max is 512x3=1536 -> ~4.1 GiB. Watch steplog-d M lines
# (reserved flat, free >= ~2 GiB) and OOM. Needs DMOE_A4_TAG; GATE forced by k38.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k45-k43-pshexpwin.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == VPD_D_CUSHION_GIB=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
D_ENV_X+=(VPD_D_CUSHION_GIB=4)
export DECODE_GMU=0.95
