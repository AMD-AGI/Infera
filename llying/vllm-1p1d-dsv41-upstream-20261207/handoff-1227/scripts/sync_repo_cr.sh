#!/usr/bin/env bash
# Mirror the crusoe work dir's text files (scripts, arms, instr sources incl. vendored kernel sources, queue entries, aiter
# tuned tables, runner) into the repo checkout (Infera dev/pd_opt/vllm_dsv41_agentx, llying/vllm-1p1d-dsv41-crusoe-20261202/w/)
# so every arm can be reproduced elsewhere. Logs / packed data are copied per run. Built .so files are not mirrored (rebuilt by
# the unit tests). 12-07: vendor/ and tune/ are now included (k33+ need tune/dmoe tables; k47 / k49 need vendor sources).
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
R=/shared_nfs/liyingli/vllm-pd-dpsk/opt/llying/vllm-1p1d-dsv41-crusoe-20261202
mkdir -p "$R/w"
rsync -a --delete --exclude '*.so' --exclude '__pycache__' --exclude '*.pyc' "$W/scripts" "$W/arms" "$W/instr" "$W/queue" "$W/tune" "$R/w/"
cp "$W/run_queue.sbatch" "$W/exclude_nodes.txt" "$R/w/"
[[ -f "$W/run_queue_xn.sbatch" ]] && cp "$W/run_queue_xn.sbatch" "$R/w/"   # two-node runner (P8D8, 12-10)
[[ -f "$W/run_queue_xnp.sbatch" ]] && cp "$W/run_queue_xnp.sbatch" "$R/w/"   # cross-QOS pair half (12-11, scripts/xn_pair.sh)
