# Screening round (12-02): formal warmup (10 per lane, same cache state as a formal run), scored window 2400 s instead of
# 3600 s (~90 min per round instead of ~110), component metrics from the steady 1200-2400 s part only (ANALYSIS_SKIP_S):
# the first 20 scored minutes have 13% shorter contexts (ISL mean 108k vs 125k for the hour, >128K share 24% vs 32%),
# from 20 min on the mix matches the hour (token-weighted ISL 263k vs 255k). End-to-end over 40 min is indicative only;
# winners get a formal 3600 s run.
source /shared_nfs/liyingli/vllm-pd-dpsk/w/queue/_c30.inc
DURATION=2400 ANALYSIS_SKIP_S=1200 EST_MIN=105
export DURATION ANALYSIS_SKIP_S
