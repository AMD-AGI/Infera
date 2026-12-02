# Screening round (12-02): formal warmup (10 per lane, same cache state as a formal run) but a 20-minute scored window
# (DURATION=1200 instead of 3600): ~70 min per round instead of ~110. Judge on component metrics (P full-step fit, D step
# fit, TTFT, prompt-token sources, KFD eviction share); end-to-end throughput is indicative only. Winners get a formal run.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DURATION=1200 EST_MIN=85
export DURATION
