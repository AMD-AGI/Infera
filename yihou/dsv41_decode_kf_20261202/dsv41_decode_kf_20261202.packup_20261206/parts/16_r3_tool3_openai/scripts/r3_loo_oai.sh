#!/bin/bash
# Round-3 tool3 LOO (indexer / router top-k contribution, research/q20261205/indexer_topk_contribution.md 7a), ON the openai
# node host, in a SECOND tool3 container on GPUS (default 4,5,6,7, --pid host for the 2nd RCCL container) next to the
# main r3 A/B (r3_t3ab_oai.sh, GPUs 0-3). Reuses the main runner's kit_t3, overlay ab_overlay6_<MAIN_TAG> and /cache
# (topk .so). Waits for the main runner's "hit smoke OK" (overlay proven on this node) before the first LOO run.
# Arms: X = all 6 ops, Xi = X minus indexer, Xt = X minus topk. Blocks (B, L), each 3 reps rotated (X Xi Xt / Xi Xt X /
# Xt X Xi). Order: B32 x L128k, 32k, 300k; B8, B40 x L128k; then B8, B40 x L32k, 300k while time remains (STOP_HHMM).
#   usage: TAG=r3l MAIN_TAG=r3o STOP_HHMM=1640 bash r3_loo_oai.sh   (node-local copy)
# Deletes nothing. Writes under $R and $NSD.
set -uo pipefail
TAG=${TAG:?}; MAIN_TAG=${MAIN_TAG:?}; STOP_HHMM=${STOP_HHMM:?}; GPUS=${GPUS:-4,5,6,7}
N=/perf_apps/yihou/dsv41_decode_kf/round3_oai; R=/data/yihou/dsv41_decode_kf_t3; NSD=$N/t3loo_$TAG
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201; MD=/data/yihou/dsv41_sgl/models/DeepSeek-V4.1-Flash
mkdir -p "$NSD"; LOG=$NSD/r3_loo.log; say() { echo "$(date -u +%FT%TZ) [r3_loo $TAG] $*" | tee -a "$LOG"; }
K=$R/kit_t3; OVL=ab_overlay6_$MAIN_TAG
[ -d "$K/$OVL/root" ] || { say "STOP: $K/$OVL missing (main runner not set up)"; exit 1; }
[ -f "$K/ab_seq_v3.sh" ] || cp "$N/ab_seq_v3.sh" "$K/ab_seq_v3.sh"
say "waiting for the main runner's hit smoke ($N/t3ab_$MAIN_TAG/r3_t3ab.log)"
cur() { awk '/] start [(]GPUS/{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$N/t3ab_$MAIN_TAG/r3_t3ab.log" 2>/dev/null; }   # the latest runner start only
until cur | grep -qE "hit smoke OK|check_hits B.* not clean|STOP:"; do sleep 20; done
cur | grep -q "hit smoke OK" || { say "STOP: main hit smoke not clean; LOO not started"; exit 1; }
export KIT_DIR=$K WORK_DIR=$R/work_$TAG CACHE_DIR=$R/cache CONTAINER=yihou-dsv41-t3$TAG IMAGE=$IMG MODEL_DIR=$MD \
  PINNED_DIGEST=$(docker image inspect -f '{{.Id}}' "$IMG") GPUS PIDHOST=1 OVL
mkdir -p "$WORK_DIR"
docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" || bash "$K/sglang_inproc/tool3_spec_step/scripts/create_container.sh" >> "$LOG" 2>&1 \
  || { say "STOP: create_container"; exit 1; }
X=moe,indexer,smla,mhc,gemm,topk; XI=moe,smla,mhc,gemm,topk; XT=moe,indexer,smla,mhc,gemm
block() {   # block B L -> 9 items, rotated reps
  local B=$1 L=$2
  echo "$B:1:$X:$L $B:1:$XI:$L $B:1:$XT:$L $B:2:$XI:$L $B:2:$XT:$L $B:2:$X:$L $B:3:$XT:$L $B:3:$X:$L $B:3:$XI:$L"
}
ITEMS="$(block 32 131072) $(block 32 32768) $(block 32 307200) $(block 8 131072) $(block 40 131072) \
$(block 8 32768) $(block 40 32768) $(block 8 307200) $(block 40 307200)"
say "LOO start: $(echo $ITEMS | wc -w) items on $CONTAINER (GPUS $GPUS)"
cd "$WORK_DIR" || exit 1
STOP_HHMM=$STOP_HHMM bash "$K/ab_seq_v3.sh" "$TAG" $ITEMS >> "$LOG" 2>&1
say "LOO runner ended: $(grep -c ' end ' "$LOG") runs ended, rc lines: $(grep -c 'rc=0' "$LOG") rc=0"
for d in "$WORK_DIR"/iterations/ab${TAG}_*; do
  [ -d "$d/kfov" ] || continue
  b=$(basename "$d" | sed -E 's/^ab[^_]+_b([0-9]+)_.*/\1/')
  docker exec "$CONTAINER" python3 /kit/$OVL/check_hits.py "/out/iterations/$(basename "$d")/kfov" --b "$b" \
    --json "/out/iterations/$(basename "$d")/check_hits.json" >> "$NSD/check_hits_loo.log" 2>&1 || true
done
(cd "$WORK_DIR/iterations" && find ab${TAG}_* -maxdepth 2 \( -name result_yihou.json -o -name launch_status.json \
  -o -name config_yihou.json -o -name check_hits.json -o -path '*/kfov/*' \) | tar -cf - -T - | tar -xf - -C "$NSD")
say "LOO DONE: results under $NSD"
