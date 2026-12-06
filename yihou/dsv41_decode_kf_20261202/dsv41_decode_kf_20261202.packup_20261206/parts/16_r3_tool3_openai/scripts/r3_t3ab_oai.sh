#!/bin/bash
# Round-3 tool3 decode-step A/B on an OPENAI (smci355) node, ON the node host (forge2 12-05). = r3_t3ab.sh adapted:
#   shared storage /perf_apps/yihou/dsv41_decode_kf/round3_oai (N) instead of crusoe NFS; node-local /data/yihou (R);
#   model /perf_apps/data/models/DeepSeek-V4.1-Flash -> /data/yihou/dsv41_sgl/models/... (aklr_e2e go_oai_aklr.sh rule);
#   the overlay root is PREBUILT on CPU ($N/ab_overlay6_r3/root from final_r3_20261204, REBUILD OK, shim CPU checks).
#   usage: TAG=r3a GPUS=0,1,2,3 STOP_HHMM=<HHMM UTC> bash r3_t3ab_oai.sh      (run from a node-local copy)
# Protocol = r5 on v3-182: A = native nightly, X = moe,indexer,smla,mhc,gemm,topk via ab_overlay6, B8/B32/B40 x L128k,
#   8 runs 8:1:A 8:2:X 32:1:X 32:2:A 32:3:A 32:4:X 40:1:X 40:2:A, no engram mount. Gates before the A/B: GPU unit smoke
#   "FAILS: none" and check_hits at B8/B32/B40. Deletes nothing. Writes under $R and $NSD.
set -uo pipefail
TAG=${TAG:?TAG}; GPUS=${GPUS:-0,1,2,3}; STOP_HHMM=${STOP_HHMM:?STOP_HHMM}
N=/perf_apps/yihou/dsv41_decode_kf/round3_oai; R=/data/yihou/dsv41_decode_kf_t3; NSD=${NSD:-$N/t3ab_$TAG}
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201; DIG=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d
MSRC=/perf_apps/data/models/DeepSeek-V4.1-Flash; MD=/data/yihou/dsv41_sgl/models/DeepSeek-V4.1-Flash
OVL=ab_overlay6_$TAG; X=moe,indexer,smla,mhc,gemm,topk
mkdir -p "$NSD" "$R"
LOG=$NSD/r3_t3ab.log; say() { echo "$(date -u +%FT%TZ) [r3_t3ab_oai $TAG $(hostname -s)] $*" | tee -a "$LOG"; }
die() { say "STOP: $*"; exit 1; }
say "start (GPUS $GPUS, STOP_HHMM $STOP_HHMM)"
# 0 image
docker image inspect "$IMG" > /dev/null 2>&1 || { say "pull $IMG"; docker pull "$IMG" >> "$NSD/pull.log" 2>&1 || die "image pull"; }
# 12-05 (n04-29): with the containerd image store the local Id differs from the registry digest; check the repo digest,
# then pin the kit's create_container.sh check to this host's local Id of that same image
docker image inspect -f '{{.RepoDigests}}' "$IMG" | grep -q "${DIG#sha256:}" || die "image repo digest differs from $DIG"
LOCAL_ID=$(docker image inspect -f '{{.Id}}' "$IMG")
# 1 model (node-local; skipped when the 48 shards and the byte total already match)
mkdir -p "$MD"; t0=$SECONDS
if [ "$(ls "$MD"/*.safetensors 2>/dev/null | wc -l)" != 48 ]; then
  say "model copy $MSRC -> $MD"
  (cd "$MSRC" && find . -type f -printf "%P\n" | xargs -P 24 -I{} sh -c "mkdir -p $MD/\$(dirname {}) && cp -n --preserve=timestamps {} $MD/{}")
fi
a=$(find "$MSRC" -type f -printf "%s\n" | awk '{s+=$1}END{print s}'); b=$(find "$MD" -type f -printf "%s\n" | awk '{s+=$1}END{print s}')
[ "$a" = "$b" ] && [ -f "$MD/config.json" ] || die "model size mismatch $a vs $b"
say "model ready ($((SECONDS - t0)) s)"
# 2 tool3 kit (node-local: the docker daemon cannot read the root-squashed NFS home)
K=$R/kit_t3
[ -d "$K/sglang_inproc" ] || { mkdir -p "$K" && tar -xzf "$N/kit_t3.tgz" -C "$K"; } || die "kit_t3.tgz"
[ -f "$K/ab_seq_v2.sh" ] || cp "$N/ab_seq_v2.sh" "$K/ab_seq_v2.sh"
[ -f "$K/ab_table.py" ] || cp "$N/ab_table.py" "$K/ab_table.py"
# 3 overlay with the prebuilt round-3 root
if [ ! -d "$K/$OVL" ]; then
  mkdir -p "$K/$OVL" && (cd "$N/ab_overlay6_r3" && tar -cf - --exclude _r3check --exclude _it --exclude __pycache__ .) | tar -xf - -C "$K/$OVL" \
    || die "overlay copy"
fi
say "overlay $OVL heads: $(python3 -c 'import json,sys; print({k[6:]: v["head"] for k, v in json.load(open(sys.argv[1])).items()})' "$K/$OVL/root/rebuild_report.json")"
# 4 container (kit script: $K -> /kit ro, $W -> /out, $C -> /cache)
export KIT_DIR=$K WORK_DIR=$R/work_$TAG CACHE_DIR=$R/cache CONTAINER=yihou-dsv41-t3$TAG IMAGE=$IMG MODEL_DIR=$MD \
  PINNED_DIGEST=$LOCAL_ID GPUS PIDHOST=${PIDHOST:-0} OVL
mkdir -p "$WORK_DIR" "$CACHE_DIR"
docker ps --format '{{.Names}}' | grep -qx "$CONTAINER" || bash "$K/sglang_inproc/tool3_spec_step/scripts/create_container.sh" >> "$LOG" 2>&1 \
  || die "create_container"
# 5 topk main module
if [ ! -f "$CACHE_DIR/aiter_topk_main/jit/module_moe_topk_kfmain.so" ]; then
  [ -d "$K/aiter_main_826369e9a_topk" ] || { mkdir -p "$K/aiter_main_826369e9a_topk" && tar -xf "$N/aiter_main_826369e9a_topk.tar" -C "$K/aiter_main_826369e9a_topk"; } || die "topk src"
  # 12-05 (n04-29, same as v3-182 12-04 and the 0.5.23 build fix): seed the build's AITER_JIT_DIR with the image's
  # prebuilt aiter JIT modules, else  there tries to JIT-build module_aiter_core and fails
  docker exec "$CONTAINER" bash -c 'J=$(env -u AITER_JIT_DIR python3 -c "import aiter.jit.core as c; print(c.get_user_jit_dir())" 2>/dev/null | tail -1); mkdir -p /cache/aiter_topk_main/jit && cp -n "$J"/*.so /cache/aiter_topk_main/jit/ && echo "seeded from $J: $(ls "$J"/*.so | wc -l)"' >> "$LOG" 2>&1
  docker exec "$CONTAINER" env -u KFOV_OPS MAIN_SRC=/kit/aiter_main_826369e9a_topk OV=/kit/$OVL DST=/cache/aiter_topk_main \
    OUT=/out/topk_main_build SMOKE=1 SMOKE_GPU=0 bash /kit/$OVL/build_topk_main.sh >> "$LOG" 2>&1
  if grep -q SHIM_LOAD_OK "$WORK_DIR/topk_main_build/build_topk_main.log"; then say "topk SHIM_LOAD_OK"
  else say "topk build failed: A/B without topk"; X=moe,indexer,smla,mhc,gemm; fi
  cp "$WORK_DIR"/topk_main_build/*.log "$WORK_DIR"/topk_main_build/*.json "$NSD/" 2>/dev/null
fi
# 6 GPU unit smoke (mhc SNR >= 28, gemm SNR >= 40, every site patched, COMMIT heads, topk .so)
docker exec "$CONTAINER" bash -lc "cd /out && PYTHONPATH=/kit/$OVL KFOV_OPS=$X KFOV_REPORT=/out/smoke6/kfov HIP_VISIBLE_DEVICES=0 \
  python3 /kit/$OVL/smoke_kfov5.py" > "$NSD/smoke6.log" 2>&1
grep -q "FAILS: none" "$NSD/smoke6.log" || die "unit smoke failed (see $NSD/smoke6.log); the overlay must not be used"
say "unit smoke OK"
# 7 hit smoke + check_hits
cd "$WORK_DIR" || die "cd"
XN=${X//,/-}
STOP_HHMM=$STOP_HHMM OSL=32 T3_EXTRA="" bash "$K/ab_seq_v2.sh" "sm$TAG" 8:1:$X 32:1:$X 40:1:$X >> "$LOG" 2>&1
for B in 8 32 40; do
  docker exec "$CONTAINER" python3 /kit/$OVL/check_hits.py "/out/iterations/absm${TAG}_b${B}_1_$XN/kfov" --b $B \
    --json "/out/iterations/absm${TAG}_b${B}_1_$XN/check_hits.json" >> "$NSD/check_hits.log" 2>&1 \
    || { say "check_hits B$B not clean (see check_hits.log)"; HITS_BAD=1; }
done
[ -z "${HITS_BAD:-}" ] && say "hit smoke OK at B8/B32/B40"
# 8 A/B
STOP_HHMM=$STOP_HHMM bash "$K/ab_seq_v2.sh" "$TAG" 8:1:A 8:2:$X 32:1:$X 32:2:A 32:3:A 32:4:$X 40:1:$X 40:2:A >> "$LOG" 2>&1
python3 "$K/ab_table.py" "$WORK_DIR/iterations" "$TAG" > "$NSD/ab_table_$TAG.md" 2>&1
for B in 8 32 40; do for d in "$WORK_DIR"/iterations/ab${TAG}_b${B}_*_moe-*; do [ -d "$d/kfov" ] || continue
  docker exec "$CONTAINER" python3 /kit/$OVL/check_hits.py "/out/iterations/$(basename "$d")/kfov" --b $B \
    --json "/out/iterations/$(basename "$d")/check_hits.json" >> "$NSD/check_hits_ab.log" 2>&1; done; done
(cd "$WORK_DIR/iterations" && find ab${TAG}_* absm${TAG}_* -maxdepth 2 \( -name result_yihou.json -o -name launch_status.json \
  -o -name config_yihou.json -o -name check_hits.json -o -path '*/kfov/*' \) | tar -cf - -T - | tar -xf - -C "$NSD")
grep -h "rc=" "$LOG" | tail -12 > "$NSD/rc_lines.txt"
say "A/B done: $NSD/ab_table_$TAG.md"
