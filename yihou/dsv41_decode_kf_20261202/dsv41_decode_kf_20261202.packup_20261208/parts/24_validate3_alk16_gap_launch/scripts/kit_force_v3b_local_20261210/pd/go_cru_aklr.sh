#!/bin/bash
# go_cru_aklr.sh <job> <node_tag(<=6)> <op> <off|on|main|native|overlay|force|forces|p256> [conc=320]
# gap kit (kit_force_v3, 2026-12-09): arm p256 = arm forces with the SRC/AKLR_MDIR given (page-256 smla schema checkout);
# CALIB=1 starts calib_window.sh in the background (profile window trigger; chain_env.sh mounts the profiler on D).
# arm forces (force kit v2 2026-12-08): exactly arm on (same checkout, rid-6 merge 648f7597) with ONE difference,
# AKLR_MDIR = the merged measured dir (smla-only force: the GEMM route stays out_of_contract under #515, so only smla changes).
# arm force (force kit 2026-12-08): exactly arm on (AKLR_DISABLE=0) with SRC = the force merge checkout and AKLR_MDIR = the
# merged measured dir (rid-6 measured + forced GEMM/smla schemas); both set by force_pass.sh through run_ab.sh.  (conc 0 = engines + router + smoke/check only)
# arm main: AKLR upstream main (bundle ref main) on D, all enabled (the PRs' own effect = on vs main).
# arm overlay: no AKLR; the Forge overlay set OVL_DIR (mounts.txt + env.txt, forge2) on D only, copied node-local first.
# arm native: no AKLR anywhere (no install, no AKLR env, op ignored) = the PD chain alone on the AKLR image. (2026-12-04, AKLR e2e of one op on the AKLR image).
# = go_cru_nightly_kfov5.sh (= go_cru_nightly.sh: the native-nightly c320 control v226nq, REPRODUCE Part C3) with ONLY the
# changes the AKLR image forces (listed below), plus AKLR installed on the D engine only:
#   P0/P1/D0 image  lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45e... (AKLR stack.json) instead of the 1.0 nightly
#   router          unchanged: sgl-router from the 1.0 nightly image (PD_RT_IMG), sticky + round_robin fallback, p2 decode
#   client          unchanged: kit run_point.sh, AgentX c320 FAST 1200 s, client image v0.5.23-rocm10-mi35x-20261111
#   GEM overlay     gem_main_r10's patch re-applied to 0.5.23's mooncake conn.py/utils.py (gem_0523/)
#   Engram GTT      overlay e1 re-applied to 0.5.23's engram.py (overlays_0523/engram)
#   PD_SGL10 off    0.5.23 has no --engram-config: the host table comes from the env (as r57), per_rank layout via E
#   PD_KEV=1        prefill --kv-events-config/--load-publish-endpoint as v226nq passed them
#   D only          AKLR checkout (validated pr branch) rw at /aklr, installed by scripts/install_aklr.sh (image aiter)
#                   before launch_server (its Triton cache env reset to the chain's /tcache); all image plugins + aklr, AKLR_SGLANG_PLUGIN=1 AKLR_AITER_PLUGIN=1;
#                   arm off: AKLR_DISABLE=<the op's contract ids>; arm on: AKLR_DISABLE=0. P has no AKLR.
JOB=${1:?job}; NODE=${2:?tag}; OP=${3:?op}; ARM=${4:?off|on}; CONC=${5:-320}
KS=$(cd "$(dirname "$0")" && pwd); source "$KS/../env.sh"
N=${FORCE_DRY_PDROOT:-/shared_nfs/yihou/dsv41_vllm_pd_20261119}; C=$N/runs/chain   # FORCE_DRY_*: dry runs only
LT=${FORCE_DRY_LT:-/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache}; D=/sgl-workspace/sglang/python/sglang/srt
M=$MODEL; export SGL_MODEL=$M
NIGHTLY=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201; CI=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
if [ "$ARM" = main ]; then   # arm main: AKLR upstream main (the bundle's main = AMD-AGI 61fb0fce), all enabled, no PR code
  B=$LOC/src/$(cat "$NFS/src/LATEST"); [ -f "$B" ] || cp -n "$(bundle_path)" "$LOC/src/"
  SRC=$LOC/src/main.$(stamp); docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$LOC:/w" --entrypoint git "$IMG" \
    clone -q --branch main "/w/src/$(basename "$B")" "/w/src/$(basename "$SRC")" || { echo "$(ts) clone main failed"; exit 1; }
  IDS=main
elif [ "$ARM" != native ] && [ "$ARM" != overlay ]; then
SRC=${SRC:-$(cat "$RES/validate/$OP.pr.latest" 2>/dev/null)}
[ -d "$SRC/.git" ] || { echo "$(ts) go_cru_aklr: no validated checkout for $OP"; exit 1; }
IDS=$(cd "$SRC" && git diff --name-only --diff-filter=AM origin/main...HEAD -- ':(glob)aklr/plugins/**/impls/**/*.json' \
  | while read -r f; do grep -m1 -o '"contract_id": *"[^"]*"' "$f" | sed 's/.*: *"\(.*\)"/\1/'; done | sort -u | paste -sd, -)
[ -n "$IDS" ] || { echo "$(ts) go_cru_aklr: no contract ids in $SRC"; exit 1; }
fi
case $ARM in off) DIS=$IDS ;; on|main|force|forces|p256) DIS=0 ;; native|overlay) DIS=none ;; *) echo "arm off|on|main|native|overlay|force|forces|p256"; exit 2 ;; esac
for i in $IMG $NIGHTLY $CI; do pull_image "$i" || { echo "$(ts) pull $i failed"; exit 1; }; done
[ "$(ls $M/*.safetensors 2>/dev/null | wc -l)" -eq 48 ] && [ -f "$M/.complete" ] || { echo "$(ts) go_cru_aklr: model incomplete at $M"; exit 1; }
mkdir -p "$(dirname "$LT")" "$LT"
[ -d $N/triton_cache_warm ] && cp -an $N/triton_cache_warm/. "$LT/" 2>/dev/null
T=s16-$NODE-2p1d4-stickyp2-mr1024-m085d084; R=$N/runs/$T
[ -e "$R" ] && { echo "$(ts) go_cru_aklr: $R exists, pick another tag"; exit 1; }
mkdir -p "$R"
# private rw copy of the validated checkout for this run's D (install_aklr.sh's editable install writes into it)
if [ "$ARM" != native ] && [ "$ARM" != overlay ]; then
  A=$LOC/src/pd.$T; cp -a "$SRC" "$A"
  NEW=$(cd "$SRC" && git diff --name-only --diff-filter=AM origin/main...HEAD -- ':(glob)aklr/plugins/**/impls/**/*.json' 2>/dev/null \
    | while read -r f; do basename "$(dirname "$f")"; done | sort -u | paste -sd, -)
  { echo "op=$OP arm=$ARM ids=$IDS AKLR_DISABLE=$DIS src=$SRC head=$(git -C "$SRC" rev-parse HEAD) img=$IMG"
    echo "new_schemas=${NEW:-none}";
    git -C "$SRC" diff --stat; } > "$R/aklr_arm.txt"
else echo "arm=$ARM (no AKLR) img=$IMG${OVL_DIR:+ overlay=$OVL_DIR}" > "$R/aklr_arm.txt"; fi
echo "$(ts) go_cru_aklr: $T op=$OP arm=$ARM AKLR_DISABLE=$DIS conc $CONC"
( for i in $(seq 1 720); do docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0" && break; sleep 5; done
  while docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0"; do t=$(date -u +%s)
    for p in 6100 6300 6200; do curl -s -m 5 http://127.0.0.1:$p/metrics 2>/dev/null | grep -E '^sglang:(num_[a-z_]+reqs|per_stage_req_latency_seconds|queue_time_seconds|kv_transfer_[a-z_]+|token_usage|cache_hit|gen_throughput|hicache|prompt_tokens_total|cached_tokens_total|prealloc|pending_prealloc)' | sed "s/^/$t $p /" >> "$R/stages.txt"; done
    sleep 15; done ) > /dev/null 2>&1 &
CWP=""
if [ "${CALIB:-0}" = 1 ]; then
  export CALIB_TDIR=$SGL_LOCAL_ROOT/$T/d0/tmp/calib
  setsid bash "$KS/calib_window.sh" "$R" "$CALIB_TDIR" "$CONC" > "$R/calib_window.log" 2>&1 < /dev/null & CWP=$!
  echo "$(ts) go_cru_aklr: calib_window.sh pid $CWP (log $R/calib_window.log)"
fi
source "$KS/chain_env.sh"
[ -n "$CWP" ] && grep -q calib_window "/proc/$CWP/cmdline" 2> /dev/null && kill "$CWP" 2> /dev/null && echo "$(ts) go_cru_aklr: stopped calib_window.sh pid $CWP"
if [ "${EXPORT:-0}" = 1 ] && [ -n "${EXD:-}" ] && [ "$CHAIN_RC" = 0 ]; then
  # aklr export on the run's dispatch counts, in a throwaway container of the image with a copy of the arm's checkout
  OX=$RES/export/$T; mkdir -p "$OX"; cp -a "$A" "$LOC/src/export.$T"
  docker run --rm ${JOB:+--label spur_job_id=$JOB} -v "$LOC/src/export.$T:/aklr" -v "$EXD:/aklr_export:ro" -v "$OX:/out" \
    --entrypoint bash "$IMG" -c 'cd /aklr && git config --global --add safe.directory "*" && pip install -q -e . > /out/pip.log 2>&1 && python3 -m aklr export --from /aklr_export --to /out/schemas --language ${EXPORT_LANG:-triton} > /out/export.log 2>&1; echo rc=$? >> /out/export.log'
  echo "$(ts) go_cru_aklr: export -> $OX ($(tail -1 "$OX/export.log"); $(find "$OX/schemas" -name '*.json' 2>/dev/null | wc -l) schema files)"
fi
echo "$(ts) go_cru_aklr: done $T rc=$CHAIN_RC"; exit "$CHAIN_RC"
