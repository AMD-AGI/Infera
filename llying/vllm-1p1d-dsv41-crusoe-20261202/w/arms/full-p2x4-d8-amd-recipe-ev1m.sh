# full-p2x4-d8-amd-recipe-ev1m (12-12): full-p2x4-d8-amd-recipe + kv_event_max_objects 1,048,576 (no lazy_offload); see
# full-p2x4-d8-amd-recipe-lazy-ev1m.sh for why. Used if X/016 shows lazy_offload does not help.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/full-p2x4-d8-amd-recipe.sh
UMBP_EXTRA_JSON='"kv_event_max_objects":1048576'
