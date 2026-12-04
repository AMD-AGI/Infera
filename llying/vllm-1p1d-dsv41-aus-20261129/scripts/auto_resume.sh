#!/usr/bin/env bash
# auto_resume.sh JOBID RUN ARM CONC GATE: wait until the held job runs again (after a preemption / requeue), prepare
# the node (stop leftover containers - user-authorised, docker stop only; load the image if missing; node_prime when
# page cache > 500 GB; NODE_CACHE), then start one pipeline round. Prints one line per step.
set -uo pipefail
J=$1 RUN=$2 ARM=$3 CONC=$4 GATE=$5
W=/perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w
until squeue -h -j $J -o %T | grep -q RUNNING; do sleep 60; done
N=$(squeue -h -j $J -o %N); echo "$(date -u +%FT%TZ) $J running on $N"
EX="p_fp4_passthrough mxfp4_quant_rt p_fp8_combine fp8_combine_g d_fp8_dispatch p_moe_chunk2"
srun --jobid=$J --overlap -w $N -N1 bash -c "
cd $W; source scripts/env.sh
ids=\$(docker ps -q); [ -n \"\$ids\" ] && { docker ps --format '{{.Names}} {{.Image}}'; docker stop -t 30 \$ids >/dev/null; echo stopped leftover containers; }
docker image inspect \$IMAGE >/dev/null 2>&1 || docker load -i /perf_apps/liyingli/images/infera-vllm-dsv41_054985cc1e03-nightly-9c1d45c2.tar | tail -1
mkdir -p \$NODE_CACHE/agentx-runtime && chmod -R 777 \$NODE_CACHE
bc=\$(free -g | awk '/Mem:/ {print \$6}'); echo buff/cache \$bc GB; (( bc > 500 )) && bash scripts/node_prime.sh 300 | grep -E 'touched|Mem:' | tail -2
bash scripts/node_bench.sh logs/prep/\$(hostname -s)-bench.txt
env ARM=$ARM CONC=$CONC GATE=$GATE UMBP_GB=800 SESSION_AFFINITY=off PREFILL_GPUS=0,1 DECODE_GPUS=4,5 EXTRA_INSTR='$EX' \
  AUX_PRIO=1 PROFILE_AT=0 STEPLOG=1 DP_NEVER_PAUSE=0 HOSTALLOC_LOG=0 RUN=$RUN bash scripts/run_aus.sh
" > $W/logs/$RUN.out 2>&1
echo "$(date -u +%FT%TZ) pipeline step ended rc=$?"
