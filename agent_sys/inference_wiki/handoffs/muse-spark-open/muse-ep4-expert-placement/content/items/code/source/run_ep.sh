#!/bin/bash
# KF2 epperm-ep4 check on historical cluster historical node GPU 4 (card32, renderD160, GPU-a5c43bd6dcd6e9f4), 1106 image; one container per call.
# usage: [KF2_UID=<hex> KF2_RD=<renderD n>] run_m.sh TAG "python3 /yihou/job/<script> args..." ; HARD END $KF2_END
set -u
TAG=$1; CMD=$2
J=historical-archive/artifact
K=historical-archive/artifact
IMG=lmsysorg/sglang-rocm@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2
UIDX=${KF2_UID:-a5c43bd6dcd6e9f4}; RD=${KF2_RD:-160}
END=$(date -u -d ${KF2_END:-2026-11-12T10:40:00Z} +%s)
cd $J && sha256sum -c SHA256 > /dev/null || { echo "sha mismatch"; exit 3; }
U=$(rocm-smi --showuse --showuniqueid --csv | grep -i $UIDX | cut -d, -f3)
[ "$U" = "0" ] || { echo "GPU $UIDX busy: use=$U"; exit 4; }
TS=$(date -u +%Y%m%dT%H%M%SZ)
RT=historical-archive/artifact
NAME=yihou-muse-kf2-p3-$TAG-$(echo $TS | tr 'TZ' 'tz')
mkdir -p $RT/root $RT/tmp $RT/cache $RT/results
CID=$(docker create --name $NAME --cpus=8 --memory=64g --shm-size=8g --network=none --ipc=private \
  --device=/dev/kfd --device=/dev/dri/renderD$RD \
  -v $RT:/yihou/runtime -v $RT/root:/root -v $RT/tmp:/tmp -v $J:/yihou/job:ro \
  -e ROCR_VISIBLE_DEVICES=GPU-$UIDX -e HIP_VISIBLE_DEVICES=0 -e HSA_ENABLE_SDMA=1 \
  -e TMPDIR=/yihou/runtime/tmp -e PYTHONPYCACHEPREFIX=/yihou/runtime/cache/pycache \
  -e TRITON_CACHE_DIR=/yihou/runtime/cache/triton -e XDG_CACHE_HOME=/yihou/runtime/cache/xdg \
  -e TORCH_EXTENSIONS_DIR=/yihou/runtime/cache/torch -e HIP_CACHE_DIR=/yihou/runtime/cache/hip \
  -e FLYDSL_RUNTIME_CACHE_DIR=/yihou/runtime/cache/flydsl -e SGLANG_JIT_CACHE_DIR=/yihou/runtime/cache/jit \
  -w /yihou/job --entrypoint bash $IMG -c "$CMD --output /yihou/runtime/results")
echo -e "$(date -u +%FT%TZ)\t$(hostname)\t$NAME\t$CID\tphase3 micro $TAG (GPU-$UIDX renderD$RD)" >> $K/containers.tsv
CAP=$((END - $(date -u +%s))); [ $CAP -gt 3000 ] && CAP=3000
timeout $CAP docker start --attach $CID > $RT/console.log 2>&1
RC=$?
[ $RC -eq 124 ] && docker stop --time 10 $CID > /dev/null
mkdir -p $K/phase3
cp -r $RT/results $K/phase3/$TAG-$TS
cp $RT/console.log $K/phase3/$TAG-$TS/console.log
docker rm $CID > /dev/null
echo "rc=$RC results $K/phase3/$TAG-$TS"
grep -v -i warn $RT/console.log | tail -40
