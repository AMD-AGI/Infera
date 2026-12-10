#!/usr/bin/env bash
# Phase 1, one op x one mode on the node: clone branch dsv41-decode-<op> from the staged bundle into a fresh node-local
# checkout, run val_in_ctr.sh in a fresh container of $IMG on the given GPUs, copy results to NFS.
# Usage: validate_op.sh <op> <pr|sglang|aiter> [gpus=0,1,2,3,4,5,6,7] [aiter=stack for pr; ignored otherwise]
# The pr-mode checkout (with the measurements validate wrote back) is what e2e_ab.sh serves; its path is recorded in
# $RES/validate/<op>.pr.latest.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
op=${1:?op}; mode=${2:?mode}; gpus=${3:-0,1,2,3,4,5,6,7}; aiter=${4:-stack}
br=dsv41-decode-$op; [ "$op" = all ] && br=local/dsv41-all   # all = merge_all.sh combined checkout (never pushed)
[ "$op" = allfix ] && br=local/dsv41-all-fix   # all + local indexer table_columns 16452 + mhc rows 84/144/180 dropped (never pushed)
S=$(stamp); tag=$op.$mode.$S
src=$LOC/src/$tag; rep=$RES/validate/$tag; mkdir -p "$rep"
exec > >(tee -a "$rep/host.log") 2>&1
B=$LOC/src/$(cat "$NFS/src/LATEST")
[ -f "$B" ] || cp -n "$(bundle_path)" "$LOC/src/"
say "validate $op mode=$mode gpus=$gpus aiter=$aiter bundle=$(basename "$B")"
name=yihou-dsv41-aklr-val-$op-$mode
docker ps -a --format '{{.Names}}' | grep -qx "$name" && { say "ERROR container $name exists (still running?)"; exit 1; }
docker_common "$name" "$gpus"
# Fresh checkout: branch head + origin/main = upstream AMD-AGI main as bundled.
docker run --rm --name "$name-clone" ${JOB:+--label spur_job_id=$JOB} -v "$LOC:/w" --entrypoint bash "$IMG" -ec "
  git clone -q --branch $br /w/src/$(basename "$B") /w/src/$tag
  cd /w/src/$tag; git config --global --add safe.directory '*'
  echo head \$(git rev-parse HEAD) origin/main \$(git rev-parse origin/main)" > "$rep/clone.txt" 2>&1 \
  || { say "ERROR clone of $br failed: $(tail -3 "$rep/clone.txt")"; exit 1; }
cat "$rep/clone.txt"
cp "$K/val_in_ctr.sh" "$rep/val_in_ctr.sh"
t0=$(date +%s)
docker run --rm "${DOCKER_ARGS[@]}" -v "$LOC:/w" -e STACK_AITER="$STACK_AITER" --workdir /w \
  --entrypoint bash "$IMG" -c "timeout --signal=TERM --kill-after=60s ${VAL_TIMEOUT_MIN:-360}m bash /w/results/validate/$tag/val_in_ctr.sh /w/src/$tag /w/results/validate/$tag $mode $aiter" \
  > "$rep/ctr.log" 2>&1
rc=$?
say "validate $op $mode rc=$rc in $(( $(date +%s) - t0 ))s; $(cat "$rep/RESULT" 2>/dev/null)"
[ "$mode" = pr ] && echo "$src" > "$RES/validate/$op.pr.latest"
echo "$src" > "$RES/validate/$op.$mode.latest"
sync_results
exit $rc
