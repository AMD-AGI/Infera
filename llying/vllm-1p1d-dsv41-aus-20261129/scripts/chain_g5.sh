#!/usr/bin/env bash
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
until grep -q "pipeline rc" $W/logs/g04-u02-dedup-c1152.out 2>/dev/null; do sleep 30; done; sleep 20
squeue -h -j 37673 -o %T | grep -q RUNNING || exit 1
EX="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"
echo "$(date -u +%FT%TZ) start g05"
srun --jobid=37673 --overlap -w smci355-ccs-aus-n10-29 -N1 env ARM=arms/a05-k39-replaycount.sh CONC=1152 GATE=1 UMBP_GB=1100 SESSION_AFFINITY=off \
  PREFILL_GPUS=0,1 DECODE_GPUS=4,5 EXTRA_INSTR="$EX" AUX_PRIO=1 PROFILE_AT=0 STEPLOG=1 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0 \
  RUN=g05-a07-umbp1100-c1152 bash $W/scripts/run_aus.sh > $W/logs/g05-a07-umbp1100-c1152.out 2>&1
echo "$(date -u +%FT%TZ) end g05 rc=$?"
