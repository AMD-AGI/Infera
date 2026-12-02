#!/usr/bin/env bash
# Mirror the crusoe work dir's text files (scripts, arms, instr sources, queue entries, runner) into the repo checkout
# (Infera dev/pd_opt/vllm_dsv41_agentx, llying/vllm-1p1d-dsv41-crusoe-20261202/w/). Logs / packed data are copied per run.
W=/shared_nfs/liyingli/vllm-pd-dpsk/w
R=/shared_nfs/liyingli/vllm-pd-dpsk/opt/llying/vllm-1p1d-dsv41-crusoe-20261202
mkdir -p "$R/w"
rsync -a --delete --exclude '*.so' --exclude '__pycache__' --exclude 'vendor' "$W/scripts" "$W/arms" "$W/instr" "$W/queue" "$R/w/"
cp "$W/run_queue.sbatch" "$W/exclude_nodes.txt" "$R/w/"
