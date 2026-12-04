#!/bin/bash
# Round 3 (copy of r2_brief_say.sh: round3_refs, forge_status_r3), ON the node (host): post each op's round-2 brief to its campaign with forge-say once that campaign's Forge has
# measured its baseline (events.jsonl baseline_measured), then confirm by the operator_message_consumed event.
# Briefs: $REFS/round3_refs/<short>_FORGE_BRIEF.md (leader 12-03; refs mounted read-only at the same path in the campaign
# containers). Runs until every op is posted and consumed or MAX_WAIT_S passes. Deletes nothing.
set -uo pipefail
FR=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge; REFS=${REFS:-/shared_nfs/yihou/dsv41_decode_kf/refs}
LOG=${LOG:-/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3/brief_say.log}
declare -A SHORT=([dsv41_mxfp8_gemm_decode]=gemm [dsv41_sparse_mla_decode]=smla [dsv41_mhc_boundary_decode]=mhc
                  [dsv41_moe_experts_decode]=moe [dsv41_indexer_decode]=indexer)
declare -A CTR=([dsv41_mxfp8_gemm_decode]=mxfp8_gemm [dsv41_sparse_mla_decode]=sparse_mla [dsv41_mhc_boundary_decode]=mhc_boundary
                [dsv41_moe_experts_decode]=moe_experts [dsv41_indexer_decode]=indexer)
declare -A posted
t0=$SECONDS
while [ $((SECONDS - t0)) -lt "${MAX_WAIT_S:-14400}" ]; do
  left=0
  for op in "${!SHORT[@]}"; do
    E=$FR/runs/$op/engine/forge_experiments/events.jsonl; B=$REFS/round3_refs/${SHORT[$op]}_FORGE_BRIEF.md
    if [ -z "${posted[$op]:-}" ]; then
      left=1
      grep -qs baseline_measured "$E" || continue
      [ -f "$B" ] || { echo "$(date -u +%FT%TZ) $op: brief $B missing" >> "$LOG"; posted[$op]=missing; continue; }
      if docker exec "yihou-dsv41kf-c-${CTR[$op]}" bash -c \
          "export HOME=$FR/home; cd $FR/runs/$op/engine && $FR/venv/bin/python -m kernelforge.cli forge-say --workspace $FR/runs/$op/engine \"\$(cat $B)\"" \
          >> "$LOG" 2>&1; then
        posted[$op]=1; echo "$(date -u +%FT%TZ) $op: posted $B" >> "$LOG"
      else
        echo "$(date -u +%FT%TZ) $op: forge-say failed (retry next pass)" >> "$LOG"
      fi
    elif [ "${posted[$op]}" = 1 ]; then
      if grep -qs operator_message_consumed "$E"; then posted[$op]=consumed; echo "$(date -u +%FT%TZ) $op: consumed" >> "$LOG"
      else left=1; fi
    fi
  done
  [ "$left" = 0 ] && { echo "$(date -u +%FT%TZ) all briefs posted and consumed" >> "$LOG"; exit 0; }
  sleep 60
done
echo "$(date -u +%FT%TZ) timeout: $(for o in "${!posted[@]}"; do echo -n "$o=${posted[$o]} "; done)" >> "$LOG"
