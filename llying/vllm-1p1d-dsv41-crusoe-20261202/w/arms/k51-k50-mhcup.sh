# k51 (12-07, crusoe) = k50 (k45 + P long-prefill-token-threshold 8192) + k49's upstream mega_mhc backport (both P and D).
# Stack of the two J candidates; needs DMOE_A4_TAG and prebuilt/PASS.json (see k49); GATE forced by k38.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/k49-k45-mhcup.sh
P_ARGS_X+=(--long-prefill-token-threshold 8192)
