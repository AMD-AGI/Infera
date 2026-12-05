#!/usr/bin/env bash
# chain_u.sh: after f07, run the a04 host-tier series on 37103 / n04-33 one after another (stops if the job leaves RUNNING).
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
until grep -q "pipeline rc" $W/logs/f07-a03-c1152.out 2>/dev/null; do sleep 30; done; sleep 20
EX="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"
for spec in "f08-u01-c1216 u01-k39-xfertiming 1216" "f09-u02-c1216 u02-k39-dedup 1216" "f10-u01-c1280 u01-k39-xfertiming 1280" "f11-u02-c1280 u02-k39-dedup 1280"; do
  set -- $spec
  squeue -h -j 37103 -o %T | grep -q RUNNING || { echo "$(date -u +%FT%TZ) job not running, stop before $1"; exit 1; }
  echo "$(date -u +%FT%TZ) start $1"
  srun --jobid=37103 --overlap -w smci355-ccs-aus-n04-33 -N1 env ARM=arms/$2.sh CONC=$3 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off \
    PREFILL_GPUS=0,1 DECODE_GPUS=4,5 EXTRA_INSTR="$EX" AUX_PRIO=1 PROFILE_AT=0 STEPLOG=1 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0 \
    RUN=$1 bash $W/scripts/run_aus.sh > $W/logs/$1.out 2>&1
  echo "$(date -u +%FT%TZ) end $1 rc=$?"; sleep 20
done
