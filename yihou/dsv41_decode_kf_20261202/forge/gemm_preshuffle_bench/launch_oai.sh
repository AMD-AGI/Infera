#!/usr/bin/env bash
# Launch the GEMM preshuffle bench on an OPENAI (smci355, MI355X) node, ON the node host, from a node-local copy of this
# script. Copies the staged kit to a NEW node-local dir /data/yihou/dsv41_gemmps/$TAG (the docker daemon may not read
# the root-squashed NFS), pulls the AKLR 0.5.23 image by digest, starts ONE container yihou-dsv41-gemmps (--rm) on GPUs
# $GPUS (default 0,1,2,3,4; never 6,7) running run_in_ctr.sh, waits, copies results to $KITN/results_$TAG.
# usage: TAG=g1 KITN=/perf_apps/yihou/dsv41_decode_kf/gemmps_kit_<stamp> [GPUS=0,1,2,3,4] [BENCH_ARGS="--max-m 256"]
#        [DEADLINE_MIN=60] [DETACH=1] bash launch_oai_<x>.sh
# Never removes or overwrites anything: refuses an existing $R or an existing container of that name.
set -euo pipefail
TAG=${TAG:?TAG}; KITN=${KITN:?KITN}
GPUS=${GPUS:-0,1,2,3,4}; BENCH_ARGS=${BENCH_ARGS:-}; DEADLINE_MIN=${DEADLINE_MIN:-0}; DETACH=${DETACH:-0}
DIG=sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
IMG=lmsysorg/sglang@$DIG          # = lmsysorg/sglang:v0.5.23-rocm10-mi35x@$DIG
NAME=yihou-dsv41-gemmps
R=/data/yihou/dsv41_gemmps/$TAG
say() { echo "$(date -u +%FT%TZ) [gemmps launch $TAG $(hostname -s)] $*"; }
die() { say "STOP: $*"; exit 1; }
case "$R" in /data/yihou/dsv41_gemmps/?*) ;; *) die "bad R $R" ;; esac
case ",$GPUS," in *,6,*|*,7,*) die "GPUs 6,7 are reserved (keep-busy burn); pick from 0-5" ;; esac
[ -e "$R" ] && die "$R exists; pick another TAG"
[ -f "$KITN/kit/bench_gemmps.py" ] && [ -f "$KITN/aklr_600448ee5.tgz" ] || die "KITN=$KITN is not a staged kit"
docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && die "container $NAME exists (inspect it; this script removes nothing)"

mkdir -p "$R/kit" "$R/aklr_src" "$R/out" "$R/cache/home"
cp -r "$KITN/kit/." "$R/kit/"
(cd "$KITN" && sha256sum -c --quiet aklr.sha256) || die "aklr archive hash"
tar -xzf "$KITN/aklr_600448ee5.tgz" -C "$R/aklr_src"
(cd "$R/kit" && sha256sum -c --quiet inputs/SOURCES.sha256) || die "kit hash"
say "kit at $R (AKLR $(cat "$KITN/AKLR_COMMIT"))"

docker image inspect "$IMG" > /dev/null 2>&1 || { say "pull $IMG"; docker pull "$IMG" > "$R/pull.log" 2>&1 || die "pull (see $R/pull.log)"; }
docker image inspect -f '{{.RepoDigests}}' "$IMG" | grep -q "${DIG#sha256:}" || die "image repo digest is not $DIG"
IMG_ID=$(docker image inspect -f '{{.Id}}' "$IMG")
say "image $IMG id $IMG_ID"
say "GPU state before start (for the record):"
(rocm-smi --showuse --showmemuse 2>/dev/null || amd-smi monitor 2>/dev/null || true) | tee "$R/gpu_state_before.txt"

n=$(awk -F, '{print NF}' <<< "$GPUS"); LANES=$(seq -s, 0 $((n - 1)))
docker run -d --rm --name "$NAME" --label owner=yihou --label yihou.kit=gemmps \
  --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
  --shm-size 16g \
  -v "$R/kit:/kit:ro" -v "$R/aklr_src:/w/aklr_src:ro" -v "$R/out:/out" -v "$R/cache:/cache" \
  -e HOME=/cache/home -e ROCR_VISIBLE_DEVICES="$GPUS" -e LANE_GPUS="$LANES" -e BENCH_ARGS="$BENCH_ARGS" \
  -e DEADLINE_MIN="$DEADLINE_MIN" -e GEMMPS_IMAGE="$IMG" -e GEMMPS_IMAGE_ID="$IMG_ID" -e GEMMPS_HOST="$(hostname -s)" \
  --entrypoint bash "$IMG" /kit/run_in_ctr.sh > "$R/container_id.txt"
say "started $NAME ($(cat "$R/container_id.txt" | cut -c1-12)) GPUs $GPUS lanes $LANES; log: $R/out/ctr.log"
[ "$DETACH" = 1 ] && { say "detached; when $NAME is gone: mkdir -p $KITN/results_$TAG && cp -r $R/out/. $KITN/results_$TAG/"; exit 0; }
while docker ps --format '{{.Names}}' | grep -qx "$NAME"; do sleep 30; done
say "container exited; $(tail -1 "$R/out/ctr.log" 2>/dev/null)"
mkdir -p "$KITN/results_$TAG" && cp -r "$R/out/." "$KITN/results_$TAG/" && say "results copied to $KITN/results_$TAG"
