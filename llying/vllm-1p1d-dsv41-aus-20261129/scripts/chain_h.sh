#!/usr/bin/env bash
# chain_u.sh: after f07, run the a04 host-tier series on 37103 / n04-33 one after another (stops if the job leaves RUNNING).
J=37673; N=smci355-ccs-aus-n10-29
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
true
EX="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"
for spec in "h01-a08-xleg1000-c1152 a08-k39-engramxleg 1152" "h02-a08b-xleg800-c1152 a08b-k39-engramxleg-umbp800 1152" "h03-a05-base-c1152 a05-k39-replaycount 1152"; do
  set -- $spec
  squeue -h -j $J -o %T | grep -q RUNNING || { echo "$(date -u +%FT%TZ) job not running, stop before $1"; exit 1; }
  echo "$(date -u +%FT%TZ) start $1"
  srun --jobid=$J --overlap -w $N -N1 env ARM=arms/$2.sh CONC=$3 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off \
    PREFILL_GPUS=0,1 DECODE_GPUS=4,5 EXTRA_INSTR="$EX" AUX_PRIO=1 PROFILE_AT=0 STEPLOG=1 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0 \
    RUN=$1 bash $W/scripts/run_aus.sh > $W/logs/$1.out 2>&1
  echo "$(date -u +%FT%TZ) end $1 rc=$?"; sleep 20
done
