#!/usr/bin/env bash
J1=412060
for i in $(seq 1 60); do st=$(squeue -h -j $J1 -o %T); [[ $st == RUNNING ]] && break; sleep 20; done
N1=$(squeue -h -j $J1 -o %N); echo "me $(hostname -s) job $SLURM_JOB_ID; holder $J1 on $N1 state $st"
out=$(timeout 120 srun --jobid $J1 -N1 -n1 -w $N1 --overlap bash -c 'echo ran-on $(hostname -s) as job $SLURM_JOB_ID' 2>&1 < /dev/null); echo "srun rc=$? out=$out"
echo "$(date -u +%FT%TZ) SRUNJ test: $(echo $out | tr '\n' ' ' | cut -c1-300)" >> /shared_nfs/liyingli/vllm-pd-dpsk/w-up/logs/summary.log
scancel $J1
