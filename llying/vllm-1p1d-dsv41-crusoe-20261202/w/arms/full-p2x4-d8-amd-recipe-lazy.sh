# full-p2x4-d8-amd-recipe-lazy (12-11): full-p2x4-d8-amd-recipe + UMBP lazy_offload (host tier written only when a block
# leaves GPU KV; no write-through duplicate). Set in the arm because leg.sh resets UMBP_EXTRA_JSON before sourcing it.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/full-p2x4-d8-amd-recipe.sh
UMBP_EXTRA_JSON='"lazy_offload":true'
