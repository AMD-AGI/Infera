#!/bin/bash
# Round-3 end + clean on the node host (v3-194 / job 383145, lease 20:54Z), run detached from a copy OUTSIDE the dir it
# deletes: /mnt/m2m_nobackup/yihou/r3_end_383145.sh. Timeline (leader 12-04 16:10Z: everything done before 20:50Z, round-3
# tool3 A/B skipped on this node):
#   until STOP_AT (HHMM, default 1955): stop each campaign container at its FORGE_EXIT; at STOP_AT stop the rest
#   then: stop re-measure, final live sync, final sealed re-measure of every engine HEAD (one-off root containers, GPUs 0-4),
#   pack -> $NS/final_r3_20261204 (patches primary), stop all yihou containers, remove our exited ones by name pattern,
#   delete the node-local dir /mnt/m2m_nobackup/yihou/dsv41_decode_kf by literal path, verify. HARD_DEADLINE (HHMM, 2035):
#   the re-measure step is abandoned at that time so pack + clean always run. Logs: $NS/r3_end.log.
set -uo pipefail
N=/shared_nfs/yihou/dsv41_decode_kf; NS=$N/forge_status_r3; R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf; F=$R/forge
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201; LOG=$NS/r3_end.log
STOP_AT=${STOP_AT:-1955}; HARD_DEADLINE=${HARD_DEADLINE:-2035}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
hhmm() { date -u +%H%M; }
declare -A C=([dsv41_mxfp8_gemm_decode]=mxfp8_gemm [dsv41_sparse_mla_decode]=sparse_mla [dsv41_mhc_boundary_decode]=mhc_boundary
              [dsv41_moe_experts_decode]=moe_experts [dsv41_indexer_decode]=indexer)
say "r3_end armed: STOP_AT $STOP_AT, HARD_DEADLINE $HARD_DEADLINE"
while :; do
  left=0
  for op in "${!C[@]}"; do
    n=yihou-dsv41kf-c-${C[$op]}
    docker ps --format '{{.Names}}' | grep -qx "$n" || continue
    left=1
    if grep -qs FORGE_EXIT "$NS/$op/phase.txt"; then
      docker stop -t 30 "$n" >/dev/null && say "stopped $n at FORGE_EXIT ($(cut -c1-80 "$NS/$op/phase.txt"))"
    elif [ "$(hhmm)" -ge "$STOP_AT" ]; then
      docker stop -t 60 "$n" >/dev/null && say "stopped $n at $STOP_AT (budget not exhausted; $(cut -c1-60 "$NS/$op/phase.txt"))"
    fi
  done
  [ "$left" = 0 ] && break
  sleep 10
done
say "all campaign containers stopped"
docker stop -t 20 yihou-dsv41kf-remeasure >/dev/null 2>&1 && say "stopped remeasure"
docker exec -i yihou-dsv41kf-monitor bash -s once < "$N/node/yihou_ctr_sync.sh" > /dev/null 2>&1 && say "live sync final pass done"
fin() { docker run --rm -i --name "yihou-dsv41kf-final-$2" --network host --ipc host --device /dev/kfd --device /dev/dri \
    --group-add video -e IS_SANDBOX=1 -e FR=$F -e NS=$NS -v $F:$F -v $NS:$NS --entrypoint bash $IMG \
    -s "$1" "$2" < "$N/node/yihou_ctr_final.sh" > "$NS/final_$1.log" 2>&1; say "final re-measure $1 GPU $2 rc=$?"; }
fin dsv41_mxfp8_gemm_decode 0 & fin dsv41_sparse_mla_decode 1 & fin dsv41_mhc_boundary_decode 2 &
fin dsv41_moe_experts_decode 3 & fin dsv41_indexer_decode 4 &
until [ -z "$(jobs -rp)" ] || [ "$(hhmm)" -ge "$HARD_DEADLINE" ]; do sleep 10; done
for g in 0 1 2 3 4; do docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41kf-final-$g" \
  && docker stop -t 10 "yihou-dsv41kf-final-$g" >/dev/null && say "final re-measure on GPU $g abandoned at HARD_DEADLINE"; done
say "finals: $(tail -5 "$NS/remeasure_final/FINAL.log" 2>/dev/null | tr '\n' ' ')"
docker exec -i yihou-dsv41kf-monitor bash -s "$NS/final_r3_20261204" < "$N/node/yihou_ctr_pack.sh" > "$NS/pack.log" 2>&1
say "pack: $(du -sh "$NS/final_r3_20261204" | cut -f1) ($(ls "$NS/final_r3_20261204/patches" | tr '\n' ' '))"
for c in $(docker ps --format '{{.Names}}' | grep -E '^yihou-(dsv41-|dsv41kf-|gpu-stress-)'); do docker stop -t 10 "$c" >/dev/null && say "stopped $c"; done
for c in $(docker ps -a --filter status=exited --format '{{.Names}}' | grep -E '^yihou-(dsv41-|dsv41kf-|gpu-stress-)'); do docker rm "$c" >/dev/null && say "removed exited $c"; done
docker run --rm -v /mnt/m2m_nobackup/yihou:/mnt/m2m_nobackup/yihou --entrypoint rm $IMG -rf /mnt/m2m_nobackup/yihou/dsv41_decode_kf
say "node-local after delete: $(ls /mnt/m2m_nobackup/yihou/ | tr '\n' ' ')"
say "containers: $(docker ps -a --format '{{.Names}}' | grep -c yihou) yihou; GPU use: $(rocm-smi --showuse | grep -o 'GPU use (%): [0-9]*' | grep -o '[0-9]*$' | tr '\n' ' ')"
say R3_CLEAN_DONE
