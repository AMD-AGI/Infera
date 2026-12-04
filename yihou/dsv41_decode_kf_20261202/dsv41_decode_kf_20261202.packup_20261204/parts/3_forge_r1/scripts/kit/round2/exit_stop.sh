#!/bin/bash
# Round-2 end (leader plan): docker stop a campaign container as soon as its phase shows FORGE_EXIT (ctr_role.sh was
# replaced under the running bash at 15:03/15:07Z; after campaign() returns bash may run a fragment of the new file).
# Polls every 10 s until all 5 are stopped or STOP_AT (HHMM UTC) - at STOP_AT stops the remaining campaigns too.
NS=/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated; LOG=$NS/exit_stop.log; STOP_AT=${STOP_AT:-2312}
declare -A C=([dsv41_mxfp8_gemm_decode]=mxfp8_gemm [dsv41_sparse_mla_decode]=sparse_mla [dsv41_mhc_boundary_decode]=mhc_boundary
              [dsv41_moe_experts_decode]=moe_experts [dsv41_indexer_decode]=indexer)
while :; do
  left=0
  for op in "${!C[@]}"; do
    n=yihou-dsv41kf-c-${C[$op]}
    docker ps --format '{{.Names}}' | grep -qx "$n" || continue
    left=1
    if grep -qs FORGE_EXIT "$NS/$op/phase.txt"; then
      docker stop -t 30 "$n" >/dev/null && echo "$(date -u +%FT%TZ) stopped $n at FORGE_EXIT ($(cut -c1-80 $NS/$op/phase.txt))" >> "$LOG"
    elif [ "$(date -u +%H%M)" -ge "$STOP_AT" ]; then
      docker stop -t 60 "$n" >/dev/null && echo "$(date -u +%FT%TZ) stopped $n at $STOP_AT (budget not exhausted; phase $(cut -c1-60 $NS/$op/phase.txt))" >> "$LOG"
    fi
  done
  [ "$left" = 0 ] && { echo "$(date -u +%FT%TZ) all campaign containers stopped" >> "$LOG"; exit 0; }
  sleep 10
done
