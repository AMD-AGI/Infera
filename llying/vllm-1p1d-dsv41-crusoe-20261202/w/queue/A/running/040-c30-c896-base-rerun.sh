# Same-node baseline RE-RUN (12-02): the queue's first round (010) ran in the node's "first run" state (P full step
# 324-335 ms vs 262-273 ms in later rounds, compaction 10-100x higher) and is not a valid reference. Later entries are
# compared with this round.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
EST_MIN=180
