#!/usr/bin/env bash
# Launch the dsv4_sparse_decode MX_QK check on an OPENAI (smci355, MI355X) node, ON the node host, from a node-local copy
# of this script. Copies the staged kit to a NEW node-local dir /data/yihou/dsv41_mxqk/$TAG, unpacks the two AKLR trees
# (PR #512 061ebd0e3 = MX on; F1 = MX off) rw there, pulls the AKLR 0.5.23 image by digest, starts ONE container
# yihou-dsv41-mxqk (--rm) on 4 GPUs ($GPUS, default 0,1,2,3; never 6,7) running run_in_ctr.sh. Detached by default:
# watch it with wait_done.sh (exits on /out/DONE or /out/STOP or when the container is gone), then copy results.
# usage: TAG=m1 KITN=/perf_apps/yihou/dsv41_decode_kf/mxqk_kit_<stamp> [GPUS=0,1,2,3] [TRIALS=3] [DEADLINE_MIN=60]
#        bash launch_oai_<x>.sh
# Never removes or overwrites anything: refuses an existing $R or an existing container of that name.
set -euo pipefail
TAG=${TAG:?TAG}; KITN=${KITN:?KITN}
GPUS=${GPUS:-0,1,2,3}; TRIALS=${TRIALS:-3}; DEADLINE_MIN=${DEADLINE_MIN:-60}
DIG=sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
IMG=lmsysorg/sglang@$DIG          # = lmsysorg/sglang:v0.5.23-rocm10-mi35x@$DIG
NAME=yihou-dsv41-mxqk
R=/data/yihou/dsv41_mxqk/$TAG
say() { echo "$(date -u +%FT%TZ) [mxqk launch $TAG $(hostname -s)] $*"; }
die() { say "STOP: $*"; exit 1; }
case "$R" in /data/yihou/dsv41_mxqk/?*) ;; *) die "bad R $R" ;; esac
case ",$GPUS," in *,6,*|*,7,*) die "GPUs 6,7 are reserved (keep-busy burn); pick from 0-5" ;; esac
[ "$(awk -F, '{print NF}' <<< "$GPUS")" = 4 ] || die "GPUS must list 4 GPUs"
[ -e "$R" ] && die "$R exists; pick another TAG"
for f in kit/mxqk_check.py aklr_pr_061ebd0e3.tgz aklr_f1.tgz archives.sha256; do [ -f "$KITN/$f" ] || die "KITN=$KITN lacks $f"; done
docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && die "container $NAME exists (inspect it; this script removes nothing)"
df -BG --output=avail /data | tail -1 | awk '{exit ($1+0 < 20)}' || die "/data has < 20 GB free"

mkdir -p "$R/kit" "$R/pr" "$R/f1" "$R/out" "$R/cache/home"
cp -r "$KITN/kit/." "$R/kit/"
(cd "$KITN" && sha256sum -c --quiet archives.sha256) || die "archive hashes"
tar -xzf "$KITN/aklr_pr_061ebd0e3.tgz" -C "$R/pr"
tar -xzf "$KITN/aklr_f1.tgz" -C "$R/f1"
(cd "$R/kit" && sha256sum -c --quiet SOURCES.sha256) || die "kit hash"
say "kit at $R"

docker image inspect "$IMG" > /dev/null 2>&1 || { say "pull $IMG"; docker pull "$IMG" > "$R/pull.log" 2>&1 || die "pull (see $R/pull.log)"; }
docker image inspect -f '{{.RepoDigests}}' "$IMG" | grep -q "${DIG#sha256:}" || die "image repo digest is not $DIG"
IMG_ID=$(docker image inspect -f '{{.Id}}' "$IMG")
say "image $IMG id $IMG_ID"
(rocm-smi --showuse --showmemuse 2>/dev/null || amd-smi monitor 2>/dev/null || true) > "$R/gpu_state_before.txt"

docker run -d --rm --name "$NAME" --label owner=yihou --label yihou.kit=mxqk \
  --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
  --shm-size 16g \
  -v "$R/kit:/kit:ro" -v "$R/pr:/w/pr" -v "$R/f1:/w/f1" -v "$R/out:/out" -v "$R/cache:/cache" \
  -e HOME=/cache/home -e ROCR_VISIBLE_DEVICES="$GPUS" -e LANE_GPUS=0,1,2,3 -e TRIALS="$TRIALS" \
  -e DEADLINE_MIN="$DEADLINE_MIN" -e MXQK_IMAGE="$IMG" -e MXQK_HOST="$(hostname -s)" \
  --entrypoint bash "$IMG" /kit/run_in_ctr.sh > "$R/container_id.txt"
say "started $NAME ($(cut -c1-12 "$R/container_id.txt")) GPUs $GPUS; log $R/out/ctr.log"
say "watch: bash $R/kit/wait_done.sh $R   (exits on DONE / STOP / container gone)"
say "then:  mkdir -p $KITN/results_$TAG && cp -r $R/out/. $KITN/results_$TAG/"
