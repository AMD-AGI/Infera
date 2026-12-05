# a03 (12-05, AUS) = k39 + decode allocator cushion 6 -> 4 GiB + decode GMU 0.945 -> 0.952 (crusoe 12-05 16:00 list:
# "cushion 6 -> 4 GiB, D KV +2%"). k23 sized the 6 GiB cushion for the 2,048-row verify maximum at S=512, k=3 (~5.4 GiB of
# transient sampler / logits blocks); with k=2 a verify step has <= 512 x 3 = 1,536 rows -> ~4.05 GiB. The 2 GiB given back
# goes to the KV cache through GMU +0.007 (x 288 GiB = 2.0 GiB): expect "Available KV cache memory" ~110.3 GiB (f05 108.26)
# and ~72.1 M tokens/rank (+1.9%). Device memory left after the cushion stays where k23 put it.
# Fail signal: decode OOM / HSA_STATUS_ERROR_OUT_OF_RESOURCES (k18 / k20 died 45-47 min into the AgentX warm-up), or
# steplog-d reserved_b climbing after the ramp -> revert to k39.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/k39-k38-k27p.sh
_d=(); for _e in "${D_ENV_X[@]}"; do [[ $_e == VPD_D_CUSHION_GIB=* ]] || _d+=("$_e"); done; D_ENV_X=("${_d[@]}")
D_ENV_X+=(VPD_D_CUSHION_GIB=4)
export DECODE_GMU=0.952
