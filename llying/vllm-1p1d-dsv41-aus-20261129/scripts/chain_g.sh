#!/usr/bin/env bash
# chain_g.sh: on 37673 / n10-29 after g01: g02 = a06 (option B) @ c1152, g03 = a05 base repeat @ c1152 (sandwich), then T6.
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w; J=37673; N=smci355-ccs-aus-n10-29
until grep -q "pipeline rc" $W/logs/g01-a05-replaycount-c1152.out 2>/dev/null; do sleep 30; done; sleep 20
EX="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"
for spec in "g02-a06-swa-c1152 a06-k39-umbpswa 1152" "g03-a05-base-c1152 a05-k39-replaycount 1152"; do
  set -- $spec
  squeue -h -j $J -o %T | grep -q RUNNING || { echo "$(date -u +%FT%TZ) job not running, stop before $1"; exit 1; }
  echo "$(date -u +%FT%TZ) start $1"
  srun --jobid=$J --overlap -w $N -N1 env ARM=arms/$2.sh CONC=$3 GATE=1 UMBP_GB=800 SESSION_AFFINITY=off \
    PREFILL_GPUS=0,1 DECODE_GPUS=4,5 EXTRA_INSTR="$EX" AUX_PRIO=1 PROFILE_AT=0 STEPLOG=1 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0 \
    RUN=$1 bash $W/scripts/run_aus.sh > $W/logs/$1.out 2>&1
  echo "$(date -u +%FT%TZ) end $1 rc=$?"; sleep 20
done
for arm in nocache replay restore; do
  squeue -h -j $J -o %T | grep -q RUNNING || exit 1
  echo "$(date -u +%FT%TZ) start t6-$arm"
  srun --jobid=$J --overlap -w $N -N1 env MOUNT_MODEL=1 MEM=300g TIMEOUT=5400 GPU=2 \
    bash $W/scripts/swa_window_test.sh t6-$arm umbp_swa_window_t6.py T6_ARM=$arm > $W/logs/swa-window/t6-$arm.srun 2>&1
  echo "$(date -u +%FT%TZ) end t6-$arm rc=$?"
done
