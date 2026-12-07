# K/005 (12-07): build infera-vllm-dsv41:054985cc1e03-dsv41f-8a13616 on this node unless its tar already exists
# (scripts/build_image_8a13616.sh: pull AMD's deepseek-v41-flash-8a13616, Infera layer at kit 054985cc1e03, GPU self-check,
# instr import probe, save to /shared_nfs/liyingli/images/). The k60 entries load the tar (pipeline_cr.sh IMAGE hook).
EST_MIN=75
entry_main() {
    local tar=/shared_nfs/liyingli/images/infera-vllm-dsv41_054985cc1e03-dsv41f-8a13616.tar
    if [[ -s $tar && -s $tar.sitepkg ]]; then echo "$(date -u +%FT%TZ) $tar exists: nothing to build"; return 0; fi
    HIP_VISIBLE_DEVICES=${PREFILL_GPUS%%,*} bash /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/build_image_8a13616.sh \
        > "/shared_nfs/liyingli/vllm-pd-dpsk/w/logs/build-8a13616-${SLURM_JOB_ID:-nojob}.log" 2>&1
    local last; last=$(tail -1 "/shared_nfs/liyingli/vllm-pd-dpsk/w/logs/build-8a13616-${SLURM_JOB_ID:-nojob}.log")
    echo "$(date -u +%FT%TZ) $RUN: $last" | tee -a /shared_nfs/liyingli/vllm-pd-dpsk/w/logs/summary.log
    [[ $last == "build ok "* ]]
}
# rc=0 node=crsuse2-m2m-v3-214 job=389673 run=cr-K-005-build-image-8a13616-1207T0632 start=2026-12-07T06:32:36Z min=4
