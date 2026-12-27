# 12-14: node_prep staged only ~16 MB of the model (the /shared_nfs/huggingface_models flat copy now holds dangling
# symlinks for the safetensors): copy the weights from the shared HF cache to the NVMe before the first round. On failure
# the queue pauses (PAUSE file), so no round starts without the weights.
# The copy runs after run_queue.sbatch's node_prime and refills the page cache (~510 GB written + the source reads), the
# state behind crusoe's slow first rounds: flush it again the same way (node_prime_ctr.sh; keep 50 GB free when alone on
# the node, 100 GB with a co-tenant, as run_queue.sbatch), here whenever more than 100 GB is cached.
EST_MIN=60; export EST_MIN
entry_main() {
    bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/stage_model_hfc.sh || { touch "$Q/PAUSE"; echo "staging failed: queue $QUEUE paused"; return 1; }
    local cache others keep
    cache=$(free -g | awk '/Mem:/ {print $6}')
    others=$(squeue -w "$(hostname -s)" -h -o %i 2>/dev/null | grep -vcx "${SLURM_JOB_ID:-x}")
    keep=50; (( others > 0 )) && keep=100
    echo "$(date -u +%FT%TZ) page cache ${cache} GB after staging; other jobs ${others}"
    if (( cache > 100 )); then
        bash /shared_nfs/liyingli/vllm-pd-dpsk/w-up/scripts/node_prime_ctr.sh "$keep"
        echo "$(date -u +%FT%TZ) page cache after node_prime_ctr: $(free -g | awk '/Mem:/ {print $6}') GB"
    fi
    cat /proc/buddyinfo
    return 0
}
# rc=0 node=crsuse2-m2m-v3-183 job=419782 run=cr-UA-005-stage-model-hfc-1214T0610 start=2026-12-14T06:10:50Z min=11
