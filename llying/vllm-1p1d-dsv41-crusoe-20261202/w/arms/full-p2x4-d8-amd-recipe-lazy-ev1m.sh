# full-p2x4-d8-amd-recipe-lazy-ev1m (12-12): full-p2x4-d8-amd-recipe-lazy + kv_event_max_objects 1,048,576 (UMBP connector
# default 65,536). The connector publishes BlockStored events for host-tier objects only up to this many tracked objects;
# a 420 GB pool holds several hundred thousand, so past the limit ("UMBP KV event tracking limit reached", ~10 min into
# AgentX in X/013/X/014) the kv-aware router no longer sees most host-cached prefixes and cannot send a replayed
# conversation to the instance that holds it. Analysis of X/014 (analysis/miss-breakdown): replays of one conversation
# land on ~3.6 of the 4 instances -> ~2.5 pt of the 11.5 % prefill miss. P2D2 (one instance) does not depend on this.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/arms/full-p2x4-d8-amd-recipe.sh
UMBP_EXTRA_JSON='"lazy_offload":true,"kv_event_max_objects":1048576'
