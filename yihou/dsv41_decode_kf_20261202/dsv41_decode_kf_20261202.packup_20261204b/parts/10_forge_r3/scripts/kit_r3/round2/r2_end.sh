#!/bin/bash
# Round-2 end on the node (host), from a node-local copy (leader plan 20:50Z): wait for the campaign containers to be
# stopped (exit_stop.sh), stop re-measure + burn, final live sync, then in parallel: final sealed re-measure of each HEAD
# (one-off containers on GPUs 4-7) and the A-vs-C profile redo (GPUs 0-3); then the tool3 A/B with the M-best overlay
# (ab_overlay4) on GPUs 0-3 until STOP_HHMM. Logs to $NS/r2_end.log. Deletes nothing.
set -uo pipefail
R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf; F=$R/forge; N=/shared_nfs/yihou/dsv41_decode_kf; NS=$N/forge_status_consolidated
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201; LOG=$NS/r2_end.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
until ! docker ps --format '{{.Names}}' | grep -q '^yihou-dsv41kf-c-'; do sleep 10; done
say "all campaign containers stopped"
for c in yihou-dsv41kf-remeasure $(docker ps --format '{{.Names}}' | grep '^yihou-gpu-stress-'); do docker stop -t 20 $c >/dev/null && say "stopped $c"; done
docker exec -i yihou-dsv41kf-monitor bash -s once < $N/node/yihou_ctr_sync.sh && say "live sync final pass done"
# final re-measure: one-off root containers (the remeasure container is stopped so GPU 3 is free for the profile)
fin() { docker run --rm -i --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video -e IS_SANDBOX=1 \
    -e FR=$F -e NS=$NS -v $F:$F -v $NS:$NS -v $N/forge_status_campaigns:$N/forge_status_campaigns:ro --entrypoint bash $IMG \
    -s "$1" "$2" < $N/node/yihou_ctr_final.sh > $NS/final_$1.log 2>&1; say "final re-measure $1 GPU $2 rc=$?"; }
( fin dsv41_mxfp8_gemm_decode 4; fin dsv41_indexer_decode 4 ) &
fin dsv41_sparse_mla_decode 5 & fin dsv41_mhc_boundary_decode 6 & fin dsv41_moe_experts_decode 7 &
bash $F/r2_cprof_redo.local.sh 0,1,2,3 prof2 >> "$LOG" 2>&1; say "A-vs-C redo rc=$?"
wait
say "finals: $(tail -5 $NS/remeasure_final/FINAL.log 2>/dev/null | tr '\n' ' ')"
# tool3 A/B with the M-best overlay
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CACHE_DIR=$R/cache_t3 MODEL_DIR=$R/models/DeepSeek-V4.1-Flash \
  CONTAINER=yihou-dsv41-t3ab2 IMAGE=$IMG PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d \
  GPUS=0,1,2,3 PIDHOST=0 OVL=ab_overlay4
cp -a $F/ab_overlay4 $KIT_DIR/ab_overlay4 2>/dev/null || docker run --rm -v $F:$F -v $KIT_DIR:$KIT_DIR --entrypoint cp $IMG -a $F/ab_overlay4 $KIT_DIR/ab_overlay4
cat $KIT_DIR/ab_overlay4/src/*/COMMIT | tr '\n' ' ' | sed 's/^/overlay4 commits: /' | while read -r l; do say "$l"; done
bash $KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh >> "$LOG" 2>&1
cd $WORK_DIR
STOP_HHMM=${STOP_HHMM:-2348} bash $KIT_DIR/ab_seq_v2.sh abr2 8:1:A 8:2:mhc,smla,gemm 32:1:A 32:2:mhc,smla,gemm \
  40:1:A 40:2:mhc,smla,gemm 32:3:mhc,smla,gemm 32:4:A >> "$LOG" 2>&1
python3 $KIT_DIR/ab_table.py $WORK_DIR/iterations abr2 > $NS/ab_table_abr2.md 2>&1
docker stop -t 10 $CONTAINER >/dev/null; docker rm $CONTAINER >/dev/null
say "R2_END_DONE (A/B table $NS/ab_table_abr2.md)"
