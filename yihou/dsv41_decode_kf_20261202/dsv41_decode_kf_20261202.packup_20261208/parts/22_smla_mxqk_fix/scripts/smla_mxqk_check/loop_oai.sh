#!/usr/bin/env bash
# MX_QK fix loop on an OPENAI node host: one persistent container yihou-dsv41-mxqk-loop (GPU $GPU) with the kit and the PR
# tree; each `try` copies a candidate dir (kernel.py and/or sparse_mla.py) from $CANDN (on /perf_apps) to node-local
# $R/cand/<name> and runs mxqk_check.py with --override-src on it. Results: $R/out/try_<name>.jsonl/.log, copied to
# $CANDN/results/. Never removes or overwrites: refuses existing cand/try names.
# usage: TAG=l1 KITN=<staged kit> CANDN=<dir on /perf_apps with cand subdirs> [GPU=4] bash loop_oai.sh start
#        ... bash loop_oai.sh try <cand name> [mxqk_check args, default: inv_rope row 180, 1 trial, base,q_no384,kexp127]
#        ... bash loop_oai.sh stop      (docker stop of this script's own container)
set -euo pipefail
TAG=${TAG:?TAG}; KITN=${KITN:?KITN}; CANDN=${CANDN:?CANDN}; GPU=${GPU:-4}
DIG=sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
IMG=lmsysorg/sglang@$DIG
NAME=yihou-dsv41-mxqk-loop
R=/data/yihou/dsv41_mxqk/loop_$TAG
say() { echo "$(date -u +%FT%TZ) [mxqk loop $TAG] $*"; }
die() { say "STOP: $*"; exit 1; }
case "$R" in /data/yihou/dsv41_mxqk/loop_?*) ;; *) die "bad R" ;; esac
case "$GPU" in 6|7) die "GPUs 6,7 are reserved" ;; esac
case "${1:-}" in
start)
  [ -e "$R" ] && die "$R exists"
  docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && die "container $NAME exists"
  mkdir -p "$R/kit" "$R/pr" "$R/cand" "$R/out" "$R/cache/home" "$R/cache/tmp"
  cp -r "$KITN/kit/." "$R/kit/"
  (cd "$KITN" && sha256sum -c --quiet archives.sha256) || die "archive hashes"
  tar -xzf "$KITN/aklr_pr_061ebd0e3.tgz" -C "$R/pr"
  docker image inspect "$IMG" > /dev/null 2>&1 || docker pull "$IMG" > "$R/pull.log" 2>&1 || die "pull"
  docker run -d --rm --name "$NAME" --label owner=yihou --label yihou.kit=mxqk-loop \
    --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --shm-size 16g \
    -v "$R/kit:/kit:ro" -v "$R/pr:/w/pr:ro" -v "$R/cand:/cand:ro" -v "$R/out:/out" -v "$R/cache:/cache" \
    -e HOME=/cache/home -e ROCR_VISIBLE_DEVICES="$GPU" -e TMPDIR=/cache/tmp -e TRITON_CACHE_DIR=/cache/triton \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e PYTHONNOUSERSITE=1 \
    -e AKLR_SGLANG_PLUGIN=0 -e AKLR_VLLM_PLUGIN=0 -e AKLR_AITER_PLUGIN=0 -e AKLR_TRACE=0 \
    --entrypoint sleep "$IMG" infinity > "$R/container_id.txt"
  say "started $NAME on GPU $GPU ($R)" ;;
try)
  c=${2:?cand name}; shift 2
  [ -d "$CANDN/$c" ] || die "no candidate $CANDN/$c"
  [ -e "$R/cand/$c" ] && die "candidate $c already copied (use a new name)"
  cp -r "$CANDN/$c" "$R/cand/$c"
  args=("$@"); [ ${#args[@]} -gt 0 ] || args=(--schemas inv_rope --rows 180 --trials 1 --cases base,q_no384,kexp127 --extra-page-sizes 128)
  say "try $c: ${args[*]}"
  docker exec "$NAME" python3 -I /kit/mxqk_check.py --aklr-src /w/pr --override-src "/cand/$c" "${args[@]}" \
    --out "/out/try_$c.jsonl" > "$R/out/try_$c.log" 2>&1; rc=$?
  echo "TRY_DONE $c rc=$rc" >> "$R/out/try_$c.log"
  mkdir -p "$CANDN/results" && cp "$R/out/try_$c.log" "$R/out/try_$c.jsonl" "$CANDN/results/" 2>/dev/null || true
  tail -4 "$R/out/try_$c.log" ;;
stop)
  docker ps --format '{{.Names}}' | grep -qx "$NAME" && docker stop "$NAME" > /dev/null && say "stopped $NAME" ;;
*) die "usage: start | try <name> [args] | stop" ;;
esac
