#!/bin/bash
# KF2 epperm-ep4 check on one assigned GPU, 1106 image; one container per call.
# Required: KF2_UID, KF2_RD, KF2_JOB_DIR, KF2_KIT_DIR, KF2_RUNTIME_DIR, KF2_END. Usage: run_ep.sh TAG "python3 /agent-sys-workspace/job/<script> args..." ; HARD END $KF2_END
set -u
TAG=$1; CMD=$2
J="${KF2_JOB_DIR:?absolute path of the original staged job scripts}"
K="${KF2_KIT_DIR:?absolute path of the original experiment kit}"
IMG=lmsysorg/sglang-rocm@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2
UIDX="${KF2_UID:?assigned GPU unique ID}"; RD="${KF2_RD:?assigned renderD minor, e.g. 128}"
END=$(date -u -d "${KF2_END:?approved allocation deadline (ISO UTC)}" +%s)
cd $J && sha256sum -c SHA256 > /dev/null || { echo "sha mismatch"; exit 3; }
U=$(rocm-smi --showuse --showuniqueid --csv | grep -i $UIDX | cut -d, -f3)
[ "$U" = "0" ] || { echo "GPU $UIDX busy: use=$U"; exit 4; }
TS=$(date -u +%Y%m%dT%H%M%SZ)
RT="${KF2_RUNTIME_DIR:?absolute task-owned runtime directory}"
[[ "$J" = /* && "$K" = /* && "$RT" = /* ]] || { echo "KF2 paths must be absolute"; exit 2; }
NAME=${OWNER_TAG:-wiki-artifact}-muse-kf2-p3-$TAG-$(echo $TS | tr 'TZ' 'tz')
mkdir -p $RT/root $RT/tmp $RT/cache $RT/results
CID=$(docker create --name $NAME --cpus=8 --memory=64g --shm-size=8g --network=none --ipc=private \
  --device=/dev/kfd --device=/dev/dri/renderD$RD \
  -v $RT:/agent-sys-workspace/runtime -v $RT/root:/root -v $RT/tmp:/tmp -v $J:/agent-sys-workspace/job:ro \
  -e ROCR_VISIBLE_DEVICES=GPU-$UIDX -e HIP_VISIBLE_DEVICES=0 -e HSA_ENABLE_SDMA=1 \
  -e TMPDIR=/agent-sys-workspace/runtime/tmp -e PYTHONPYCACHEPREFIX=/agent-sys-workspace/runtime/cache/pycache \
  -e TRITON_CACHE_DIR=/agent-sys-workspace/runtime/cache/triton -e XDG_CACHE_HOME=/agent-sys-workspace/runtime/cache/xdg \
  -e TORCH_EXTENSIONS_DIR=/agent-sys-workspace/runtime/cache/torch -e HIP_CACHE_DIR=/agent-sys-workspace/runtime/cache/hip \
  -e FLYDSL_RUNTIME_CACHE_DIR=/agent-sys-workspace/runtime/cache/flydsl -e SGLANG_JIT_CACHE_DIR=/agent-sys-workspace/runtime/cache/jit \
  -w /agent-sys-workspace/job --entrypoint bash $IMG -c "$CMD --output /agent-sys-workspace/runtime/results")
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
