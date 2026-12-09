#!/usr/bin/env bash
# Pre-step for the crusoe gap-attribution pass (forge2 12-09): aklr validate --validators audit,bench of the two
# dsv4_sparse_decode@1.0 schemas in 3 AKLR trees, one after another on ONE GPU:
#   pr_061ebd0e3 (PR #512 as shipped, MX_QK on, broken on > 2 GiB pools), f1 (MX_QK off), mxfix (MX_QK on + EXACT fix).
# Runs ON the node host. Copies this dir's v_all/ to a NEW node-local dir under /mnt/m2m_nobackup/yihou (docker cannot
# use NFS runtime dirs on crusoe), runs container yihou-dsv41-mxqk-v3 (--rm, 0.5.23 image by digest), waits for the
# in-container marker (ALL_DONE) or the container exiting or DEADLINE_MIN, then copies logs + reports to $RES/validate3/
# and writes $RES/validate3/DONE (with each tree's rc) or $RES/validate3/STOP (reason). Exit 0 on DONE, 1 on STOP.
# usage: RES=<results dir> [GPU=0] [DEADLINE_MIN=14] bash run_validate3.sh
# Deletes nothing; refuses an existing work dir, output dir or container.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RES=${RES:?RES}; GPU=${GPU:-0}; DEADLINE_MIN=${DEADLINE_MIN:-14}
DIG=sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
IMG=lmsysorg/sglang:v0.5.23-rocm10-mi35x@$DIG
NAME=yihou-dsv41-mxqk-v3
W=/mnt/m2m_nobackup/yihou/mxqk_validate3_$(date -u +%Y%m%d-%H%M%S)
O=$RES/validate3
say() { echo "$(date -u +%FT%TZ) [validate3 $(hostname -s)] $*" | tee -a "$O/run.log"; }
stop() { say "STOP: $*"; echo "$*" > "$O/STOP"; exit 1; }
[ -e "$O" ] && { echo "$O exists; refusing"; exit 1; }
mkdir -p "$O"
case "$W" in /mnt/m2m_nobackup/yihou/mxqk_validate3_?*) ;; *) stop "bad W $W" ;; esac
case "$(hostname -s)" in crsuse2-m2m-*) ;; *) [ "${FORCE_HOST:-0}" = 1 ] || stop "not a crusoe compute node ($(hostname -s)); FORCE_HOST=1 to override" ;; esac
[ -d /mnt/m2m_nobackup ] && [ -w /mnt/m2m_nobackup ] || stop "/mnt/m2m_nobackup missing or not writable"
[ -e "$W" ] && stop "$W exists"
docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && stop "container $NAME exists"
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS) || stop "kit hashes ($HERE/SHA256SUMS)"
mkdir -p "$W/cand" "$W/out" "$W/cache/home" "$W/cache/tmp" || stop "mkdir $W"
cp -r "$HERE/v_all" "$W/cand/v_all" || stop "copy v_all"
(cd "$W/cand/v_all" && [ -f validate3.sh ] && [ -f aklr_mxfix.tgz ]) || stop "v_all copy incomplete"
docker image inspect "$IMG" > /dev/null 2>&1 || { say "pull $IMG"; timeout 600 docker pull "$IMG" > "$O/pull.log" 2>&1; } \
  || stop "image $IMG not on this node and pull failed (see $O/pull.log)"
say "work $W, GPU $GPU, deadline ${DEADLINE_MIN} min"
docker run -d --rm --name "$NAME" --label owner=yihou --label yihou.kit=mxqk-validate3 \
  --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --shm-size 16g \
  --mount "type=bind,src=$W/cand,dst=/cand,readonly" --mount "type=bind,src=$W/out,dst=/out" \
  --mount "type=bind,src=$W/cache,dst=/cache" \
  -e HOME=/cache/home -e TMPDIR=/cache/tmp -e TRITON_CACHE_DIR=/cache/triton -e ROCR_VISIBLE_DEVICES="$GPU" \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e PYTHONNOUSERSITE=1 \
  -e AKLR_SGLANG_PLUGIN=0 -e AKLR_VLLM_PLUGIN=0 -e AKLR_AITER_PLUGIN=0 -e AKLR_TRACE=0 \
  --entrypoint bash "$IMG" -c "timeout $((DEADLINE_MIN * 60 - 30)) bash /cand/v_all/validate3.sh; echo CTR_EXIT=\$? >> /out/validate3.rc" \
  > "$O/container_id.txt" || stop "docker run"
end=$(( $(date +%s) + DEADLINE_MIN * 60 ))
until grep -qE "ALL_DONE|CTR_EXIT" "$W/out/validate3.rc" 2>/dev/null || ! docker ps --format '{{.Names}}' | grep -qx "$NAME" \
      || [ "$(date +%s)" -ge "$end" ]; do sleep 10; done
docker ps --format '{{.Names}}' | grep -qx "$NAME" && { say "deadline: docker stop $NAME (own container)"; docker stop "$NAME" > /dev/null; }
cp "$W/out/"*.log "$W/out/validate3.rc" "$O/" 2>/dev/null
for t in pr_061ebd0e3 f1 mxfix; do [ -d "$W/out/validate3_$t" ] && cp -r "$W/out/validate3_$t" "$O/"; done
grep -h -E "bench: \[|audit: |validation (passed|failed)" "$O"/validate3_*.log > "$O/summary.txt" 2>/dev/null
if grep -q ALL_DONE "$O/validate3.rc" 2>/dev/null; then cp "$O/validate3.rc" "$O/DONE"; say "DONE: $(tr '\n' ' ' < "$O/DONE")"; exit 0; fi
stop "no ALL_DONE marker (see $O/validate3.rc and logs)"
