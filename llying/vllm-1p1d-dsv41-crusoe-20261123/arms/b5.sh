# b5 (11-28 21:15) = b4 + router session affinity off (R31: +1.3% same node). SESSION_AFFINITY is a router setting:
# pass SESSION_AFFINITY=off in the run env. Do NOT combine with the per-rank OffloadingConnector tier (R33/R34: collapse).
source /home/liyingli/bench_agentx/vllm-dsv41-crusoe-20261123/arms/b4.sh
