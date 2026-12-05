#!/usr/bin/env bash
# Phase 1 queue: every op branch present in the bundle, modes pr then sglang (+ aiter when the branch touches
# aklr/plugins/aiter), on two 4-GPU lanes in parallel (lane A GPUs 0-3, lane B 4-7). Ops alternate between lanes.
# Usage: validate_all.sh [ops="mhc smla indexer moe gemm"] [lanes="0,1,2,3 4,5,6,7"]
# Env: MODES (default "pr sglang"), PR_AITER (stack|image, default stack).
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
ops=${1:-$OPS_ALL}; lanes=(${2:-0,1,2,3 4,5,6,7})
mkdir -p "$RES/validate"; exec > >(tee -a "$RES/validate/queue.log") 2>&1
B=$LOC/src/$(cat "$NFS/src/LATEST"); [ -f "$B" ] || cp -n "$(bundle_path)" "$LOC/src/"
heads=$(docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$LOC:/w" --entrypoint git "$IMG" ls-remote "/w/src/$(basename "$B")")
echo "$heads" > "$RES/validate/bundle_heads_$(stamp).txt"
present=(); for op in $ops; do grep -q "refs/heads/dsv41-decode-$op\$" <<< "$heads" && present+=("$op") || say "skip $op: no branch in bundle"; done
say "ops ${present[*]} lanes ${lanes[*]} modes ${MODES:-pr sglang}"
lane() {  # lane <gpus> <ops...>
  local g=$1; shift
  for op in "$@"; do
    local modes=${MODES:-pr sglang}
    touches=$(docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$LOC:/w" --entrypoint bash "$IMG" -c \
      "cd /tmp && git clone -q --bare /w/src/$(basename "$B") b && git -C b diff --name-only main...dsv41-decode-$op | grep -c '^aklr/plugins/aiter/'" 2>/dev/null)
    [ "${touches:-0}" -gt 0 ] && [[ " $modes " != *" aiter "* ]] && modes="$modes aiter"
    for m in $modes; do bash "$K/validate_op.sh" "$op" "$m" "$g" "${PR_AITER:-stack}"; done
  done
}
A=(); Bl=(); i=0; for op in "${present[@]}"; do if (( i++ % 2 == 0 )); then A+=("$op"); else Bl+=("$op"); fi; done
if (( ${#lanes[@]} >= 2 )); then
  lane "${lanes[0]}" "${A[@]}" & la=$!
  lane "${lanes[1]}" "${Bl[@]}" & lb=$!
  wait $la $lb
else
  lane "${lanes[0]}" "${present[@]}"
fi
say "validate queue done"
for f in "$RES"/validate/*/RESULT; do [ -f "$f" ] && echo "$(basename "$(dirname "$f")"): $(cat "$f")"; done
sync_results
