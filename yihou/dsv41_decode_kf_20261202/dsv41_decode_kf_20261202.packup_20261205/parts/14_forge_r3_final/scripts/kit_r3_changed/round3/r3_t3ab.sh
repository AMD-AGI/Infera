#!/bin/bash
# Round 3, ON the node host: ONE command for the tool3 decode-step A/B of a Forge pack with ab_overlay6 (forge2 12-04).
#   usage: TAG=r3a PACK=<dir holding patches/<run>/*.patch + LOG.txt> GPUS=0,1,2,3 STOP_HHMM=<HHMM UTC> bash r3_t3ab.sh
# Steps (each skipped when its marker exists; run from a NODE-LOCAL copy, never from NFS):
#   1 model node-local (NFS -> $R/models, 12 parallel cp; marker COPY_DONE)
#   2 tool3 kit: NFS round2/kit_t3.tgz + ab_seq_v2.sh + ab_table.py -> $R/kit_t3 (no engram mount, as r5 on v3-182)
#   3 overlay: NFS round3/ab_overlay6 -> $R/kit_t3/ab_overlay6_$TAG, root rebuilt from PACK by tools/rebuild_src.py on the
#     kit stage engines (blob-chain check; REBUILD OK required); expected HEADs then come from root/rebuild_report.json
#   4 topk main module build (aiter main 826369e9a subset, NFS round3/aiter_main_826369e9a_topk.tar) unless the .so exists
#   5 container + GPU unit smoke (FAILS: none required) + tool3 hit smoke B8/B32/B40 + check_hits
#   6 A/B: 8:1:A 8:2:X 32:1:X 32:2:A 32:3:A 32:4:X 40:1:X 40:2:A (X = all 6 ops) -> $NSD/ab_table_<TAG>.md
# Deletes nothing. Writes under $R (node-local yihou dir) and $NSD (NFS yihou dir).
set -uo pipefail
TAG=${TAG:?TAG}; PACK=${PACK:?PACK}; GPUS=${GPUS:-0,1,2,3}; STOP_HHMM=${STOP_HHMM:?STOP_HHMM}
R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf; N=/shared_nfs/yihou/dsv41_decode_kf; NSD=${NSD:-$N/forge_status_r3/t3ab_$TAG}
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201; DIG=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d
MSRC=${MSRC:-/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash}; MD=$R/models/DeepSeek-V4.1-Flash
STAGE=${STAGE:-$R/forge/kit/stage}   # the campaign kit's engine sources (setup_node.sh copy); base of every pack
OVL=ab_overlay6_$TAG; X=moe,indexer,smla,mhc,gemm,topk
mkdir -p "$NSD" "$R"
LOG=$NSD/r3_t3ab.log; say() { echo "$(date -u +%FT%TZ) [r3_t3ab $TAG] $*" | tee -a "$LOG"; }
die() { say "STOP: $*"; exit 1; }
# 1 model
if [ ! -f "$R/models/COPY_DONE" ]; then
  say "model copy $MSRC -> $MD"; mkdir -p "$MD"; t0=$SECONDS
  ( cd "$MSRC" && for f in $(ls | grep -v safetensors); do cp -rn "$f" "$MD/"; done
    ls *.safetensors | xargs -P 12 -I{} cp -n {} "$MD/{}" )
  [ "$(ls "$MD"/*.safetensors | wc -l)" = "$(ls "$MSRC"/*.safetensors | wc -l)" ] || die "model copy incomplete"
  echo done > "$R/models/COPY_DONE"; say "model copy done in $((SECONDS - t0)) s"
fi
# 2 tool3 kit
K=$R/kit_t3
if [ ! -d "$K/sglang_inproc" ]; then
  mkdir -p "$K" && tar -xzf "$N/round2/kit_t3.tgz" -C "$K" || die "kit_t3.tgz"
fi
[ -f "$K/ab_seq_v2.sh" ] || cp "$N/round3/ab_seq_v2.sh" "$K/ab_seq_v2.sh"
[ -f "$K/ab_table.py" ] || cp "$N/round3/ab_table.py" "$K/ab_table.py"
# 3 overlay + root from PACK
if [ ! -f "$K/$OVL/root/rebuild_report.json" ]; then
  [ -e "$K/$OVL" ] && die "$K/$OVL exists without a root; pick a new TAG"
  cp -r "$N/round3/ab_overlay6" "$K/$OVL" || die "overlay copy"
  python3 -I "$K/$OVL/tools/rebuild_src.py" "$STAGE" "$PACK/patches" "$K/$OVL/root" "round-3 $TAG" > "$NSD/rebuild.log" 2>&1
  tail -1 "$NSD/rebuild.log" | grep -q "REBUILD OK" || die "rebuild failed (see $NSD/rebuild.log)"
fi
say "overlay $OVL heads: $(python3 -c 'import json,sys; print({k[6:]: v["head"] for k, v in json.load(open(sys.argv[1])).items()})' "$K/$OVL/root/rebuild_report.json")"
# 5a container (tool3 kit script; mounts $K -> /kit ro, $W -> /out, $C -> /cache)
export KIT_DIR=$K WORK_DIR=$R/work_t3_$TAG CACHE_DIR=$R/cache_t3 MODEL_DIR=$MD CONTAINER=yihou-dsv41-t3$TAG IMAGE=$IMG \
  PINNED_DIGEST=$DIG GPUS PIDHOST=0 OVL
mkdir -p "$WORK_DIR" "$CACHE_DIR"
for c in $(docker ps --format '{{.Names}}' | grep -E '^yihou-gpu-stress-.*-g[0-3]$'); do docker stop -t 10 "$c" >/dev/null && say "stopped burn $c"; done
docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" || bash "$K/sglang_inproc/tool3_spec_step/scripts/create_container.sh" >> "$LOG" 2>&1 \
  || die "create_container"
# 4 topk main module
if [ ! -f "$CACHE_DIR/aiter_topk_main/jit/module_moe_topk_kfmain.so" ]; then
  [ -d "$K/aiter_main_826369e9a_topk" ] || { mkdir -p "$K/aiter_main_826369e9a_topk" && tar -xf "$N/round3/aiter_main_826369e9a_topk.tar" -C "$K/aiter_main_826369e9a_topk"; } || die "topk src"
  docker exec "$CONTAINER" env -u KFOV_OPS MAIN_SRC=/kit/aiter_main_826369e9a_topk OV=/kit/$OVL DST=/cache/aiter_topk_main \
    OUT=/out/topk_main_build SMOKE=1 SMOKE_GPU=0 bash /kit/$OVL/build_topk_main.sh >> "$LOG" 2>&1
  grep -q SHIM_LOAD_OK "$WORK_DIR/topk_main_build/build_topk_main.log" || { say "topk build failed: A/B without topk"; X=moe,indexer,smla,mhc,gemm; }
fi
# 5b GPU unit smoke
docker exec "$CONTAINER" bash -lc "cd /out && PYTHONPATH=/kit/$OVL KFOV_OPS=$X KFOV_REPORT=/out/smoke6/kfov HIP_VISIBLE_DEVICES=0 \
  python3 /kit/$OVL/smoke_kfov5.py" > "$NSD/smoke6.log" 2>&1
grep -q "FAILS: none" "$NSD/smoke6.log" || die "unit smoke failed (see $NSD/smoke6.log); overlay must not be used"
say "unit smoke OK"
# 5c hit smoke + check_hits
cd "$WORK_DIR" || die "cd"
XN=${X//,/-}
STOP_HHMM=$STOP_HHMM OSL=32 T3_EXTRA="" bash "$K/ab_seq_v2.sh" "sm$TAG" 8:1:$X 32:1:$X 40:1:$X >> "$LOG" 2>&1
for B in 8 32 40; do
  docker exec "$CONTAINER" python3 /kit/$OVL/check_hits.py "/out/iterations/absm${TAG}_b${B}_1_$XN/kfov" --b $B \
    --json "/out/iterations/absm${TAG}_b${B}_1_$XN/check_hits.json" >> "$NSD/check_hits.log" 2>&1 || die "check_hits B$B (see $NSD/check_hits.log)"
done
say "hit smoke OK at B8/B32/B40"
# 6 A/B
STOP_HHMM=$STOP_HHMM bash "$K/ab_seq_v2.sh" "$TAG" 8:1:A 8:2:$X 32:1:$X 32:2:A 32:3:A 32:4:$X 40:1:$X 40:2:A >> "$LOG" 2>&1
python3 "$K/ab_table.py" "$WORK_DIR/iterations" "$TAG" > "$NSD/ab_table_$TAG.md" 2>&1
grep -h "rc=" "$LOG" | tail -12 > "$NSD/rc_lines.txt"
say "A/B done: $NSD/ab_table_$TAG.md (check every rc= line in rc_lines.txt; X runs need check_hits too)"
