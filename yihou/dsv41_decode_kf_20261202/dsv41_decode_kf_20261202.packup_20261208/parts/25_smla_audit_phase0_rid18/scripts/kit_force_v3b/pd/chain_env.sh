# gap kit (kit_force_v3, 2026-12-09): + CALIB=1 block (D-only profiler mounts/env), arm p256 (= forces with another
# checkout/measured dir), runner s3_pd_2p1d4_8g.sh (= 8k + PD_BEFORE_STOP hook). Otherwise unchanged from kit_force_v2.
# chain_env.sh (2026-12-04, split out of go_cru_aklr.sh after the alf2 failure): builds the engine/router env and starts
# s3_pd_2p1d4_8k.sh. Sourced by go_cru_aklr.sh with ARM OP DIS SRC A R T CONC JOB KS LT D IMG NIGHTLY CI NFS RES set.
# alf2 (14:44Z) bug it fixes: a comment + assignment had been inserted between the backslash-continued env-prefix lines,
# so PD_IMG/PD_RT_IMG/PD_CLIENT_IMG/PD_ROUTER_KIND/router policies became plain shell variables and the chain ran the lib
# defaults (11-11 image, gateway router). CHAIN_RUNNER (dry run): replaces "bash s3_pd_2p1d4_8k.sh" (e.g. a script that
# prints its env); test_chain_env.sh checks the exported PD_* values.
E="HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 SGLANG_ENGRAM_HOST_GTT=1 HSA_USERPTR_FOR_PAGED_MEM=0 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank"
# AKLR_TRACE=all (default, both arms): each process logs each distinct call once ([aklr op]/[aklr plugin]), so the cost is
# per distinct point, not per call (aklr/core/runtime/dispatch/_trace.py); trace_summary.py counts served/fallback per contract.
# SGLANG_PLUGINS unset on D (lead 12-04): D loads the image's plugins (sgl_amd_mono, smg-servicer, smg-zmq) plus aklr, as the
# image default; AKLR README: the two monokernel plugins conflict only under --enable-amd-monokernel, which this chain does not pass.
AE="AKLR_SGLANG_PLUGIN=1 AKLR_AITER_PLUGIN=1 AKLR_DISABLE=$DIS AKLR_TRACE=${AKLR_TRACE:-all}"
DPRE='cd /aklr && git config --global --add safe.directory "*" && bash scripts/install_aklr.sh /cache/aklr sglang image > /yihou/run/aklr_install.log 2>&1 && set -a && . /cache/aklr/aklr.env && set +a && export TRITON_CACHE_DIR=/tcache && cd / && '
X="--routing-key-header x-smg-routing-key --sticky-fallback-policy round_robin --sticky-idle-secs 3600"
OV="$KS/../overlays_0523/engram/engram.py:$D/layers/engram.py"
# Measurements: aklr validate does not edit the checkout; it writes measured schemas to <out>/schemas laid out as the
# checkout. AKLR_MEASURED_DIR points D at them (aklr/core/platform/env.py:113), as #469 served "the measurements its own
# validation wrote back". Same in both arms (off disables the contracts anyway).
DRO=""
if [ "$ARM" = off ] || [ "$ARM" = on ] || [ "$ARM" = force ] || [ "$ARM" = forces ] || [ "$ARM" = p256 ]; then
  MDIR=${AKLR_MDIR:-$RES/validate/$(basename "$SRC")/validation-report/schemas}  # force kit: AKLR_MDIR set per arm
  [ -d "$MDIR" ] || { echo "$(ts) go_cru_aklr: no measured schemas at $MDIR"; exit 1; }
  DRO="$MDIR:/aklr_measured"; AE="$AE AKLR_MEASURED_DIR=/aklr_measured"; echo "measured_dir=$MDIR" >> "$R/aklr_arm.txt"
fi
if [ "$ARM" = native ] || [ "$ARM" = overlay ]; then AE=""; DPRE=""; DRW=""; else DRW="$A:/aklr"; fi
# arm overlay: OVL_DIR (a yihou dir with mounts.txt "<src rel|abs>:<ctr path>" per line and env.txt "K=V" per line) is
# copied node-local ($LOC/overlay/$T) and mounted read-only on D only, with env.txt added to D's env; no AKLR at all.
if [ "$ARM" = overlay ]; then
  [ -f "${OVL_DIR:-/nonexistent}/mounts.txt" ] || { echo "$(ts) chain_env: OVL_DIR/mounts.txt missing (${OVL_DIR:-unset})"; CHAIN_RC=2; return 2 2>/dev/null || exit 2; }
  OVL_L=$LOC/overlay/$T; mkdir -p "$OVL_L"; cp -a "$OVL_DIR/." "$OVL_L/"
  # forge2's topk .so build (contract: build_topk_0523.sh <out dir>, run in a one-off image container, /ovl = node-local copy rw)
  if [ -f "$OVL_L/build_topk_0523.sh" ] && [ -z "${CHAIN_DRY_BUILD:-}" ]; then
    mkdir -p "$OVL_L/topk"
    docker run --rm --name "yihou-dsv41-aklr-topk-$(stamp)" ${JOB:+--label spur_job_id=$JOB} --device /dev/kfd --device /dev/dri \
      --group-add video --security-opt seccomp=unconfined -v "$OVL_L:/ovl" --entrypoint bash "$IMG" /ovl/build_topk_0523.sh /ovl/topk \
      > "$R/overlay_topk_build.log" 2>&1 \
      || { echo "$(ts) chain_env: overlay topk build failed (see $R/overlay_topk_build.log)"; CHAIN_RC=2; return 2 2>/dev/null || exit 2; }
    echo "overlay_topk_build=ok $(ls "$OVL_L/topk" | tr '\n' ' ')" >> "$R/aklr_arm.txt"
  fi
  while IFS= read -r m; do
    [ -z "$m" ] || [ "${m:0:1}" = "#" ] && continue
    src=${m%%:*}; dst=${m#*:}; [ "${src:0:1}" = / ] || src=$OVL_L/$src
    [ -e "$src" ] || { echo "$(ts) chain_env: overlay mount source missing: $src"; CHAIN_RC=2; return 2 2>/dev/null || exit 2; }
    DRO="$DRO $src:$dst"
  done < "$OVL_L/mounts.txt"
  [ -f "$OVL_L/env.txt" ] && AE="$(grep -vE '^\s*(#|$)' "$OVL_L/env.txt" | tr '\n' ' ')"
  { echo "overlay_dir=$OVL_DIR (copied to $OVL_L)"; echo "overlay_mounts=$DRO"; echo "overlay_env=$AE"; } >> "$R/aklr_arm.txt"
fi
# EXPORT=1 (arms off/on): AKLR_EXPORT on D, node-local dir $LOC/export/$T mounted rw at /aklr_export; go_cru_aklr.sh
# runs `python -m aklr export` on it after the run (aklr/plugins/aiter/README.md "Workflow" steps 1-2).
if [ "${EXPORT:-0}" = 1 ] && { [ "$ARM" = off ] || [ "$ARM" = on ]; }; then
  EXD=$LOC/export/$T; mkdir -p "$EXD"; DRW="$DRW $EXD:/aklr_export"
  AE="$AE AKLR_EXPORT=1 AKLR_EXPORT_DIR=/aklr_export"; echo "export_dir=$EXD" >> "$R/aklr_arm.txt"
fi
# PROBE_SMLA=1 (arms off/on, D only, kit-local debug, never in a PR): the smla route file replaced read-only by
# probe/dsv4_decode_route_probe.py (logs "[aklr probe smla ...]" once per distinct guard outcome). Only when the
# checkout's route file is the exact base the probe was made from (sha in probe/base.sha256).
if [ "${PROBE_SMLA:-0}" = 1 ] && { [ "$ARM" = off ] || [ "$ARM" = on ]; }; then
  RF=aklr/plugins/sglang/layers/sparse_mla/dsv4_decode_route.py
  if [ "$(sha256sum "$A/$RF" | cut -c1-64)" = "$(cat "$KS/probe/base.sha256")" ]; then
    DRO="$DRO $KS/probe/dsv4_decode_route_probe.py:/aklr/$RF"; echo "probe_smla=on" >> "$R/aklr_arm.txt"
  else echo "$(ts) chain_env: PROBE_SMLA skipped: $RF differs from the probe's base"; echo "probe_smla=skipped(base differs)" >> "$R/aklr_arm.txt"; fi
fi
# CALIB=1 (gap kit kit_force_v3, 2026-12-09; DESIGN.md 2.2): calibrated rocprofiler-sdk json-tool window in D only, all arms.
# Read-only D mounts: the fork build at /calib/build, hook v2 at /calib/hook_pth, its boot file as <site>/zzz_calib_boot.pth
# (sorts after the overlay's zz_kfov6_0523.pth), and the fork librocprofiler-sdk over every image librocprofiler-sdk.so.1
# (real paths from calib_build.sh's image_facts.env); D env LD_LIBRARY_PATH=/calib/build/lib:<image value>. The hook is
# gated by /tmp/calib/ENABLE in D's /tmp (host dir $SGL_LOCAL_ROOT/$T/d0/tmp), created here; P/router get nothing.
# s3_pd_2p1d4_8g.sh runs PD_BEFORE_STOP=calib_finalize.sh after the last point and before the engines stop.
CALIB_DENV=""; MOE_DEXTRA=""
if [ "${CALIB:-0}" = 1 ]; then
  CL=${CALIB_LCP:-$CAL_LCP}; CF=$CL/image_facts.env
  if [ ! -f "$CL/build/BUILD_OK" ] || [ ! -f "$CF" ]; then echo "$(ts) chain_env: CALIB=1 but no calib build at $CL"; CHAIN_RC=2; return 2 2>/dev/null || exit 2; fi
  C_LD=$(grep -m1 '^IMG_LD_LIBRARY_PATH=' "$CF" | cut -d= -f2-); C_SOS=$(grep -m1 '^SDK_SO_REAL=' "$CF" | cut -d= -f2-)
  C_SITE=$(grep -m1 '^SITE=' "$CF" | cut -d= -f2-); C_FORK=$(grep -m1 '^FORK_SO=' "$CF" | cut -d= -f2-)
  if [ -z "$C_SOS" ] || [ -z "$C_SITE" ] || [ ! -f "$C_FORK" ]; then echo "$(ts) chain_env: incomplete $CF"; CHAIN_RC=2; return 2 2>/dev/null || exit 2; fi
  HP=$(cd "$KS/../calib/hook_pth" && pwd)
  DRO="$DRO $CL/build:/calib/build $HP:/calib/hook_pth $HP/zzz_calib_boot.pth:$C_SITE/zzz_calib_boot.pth"
  for so in $C_SOS; do DRO="$DRO $C_FORK:$so"; done
  CALIB_DENV="LD_LIBRARY_PATH=/calib/build/lib${C_LD:+:$C_LD}"
  # AKLR arms source /cache/aklr/aklr.env (set -a) after the docker env; put /calib/build/lib first again after it
  [ -n "$DPRE" ] && DPRE="$DPRE"'export LD_LIBRARY_PATH=/calib/build/lib:${LD_LIBRARY_PATH:-} && '
  CALIB_TDIR=${CALIB_TDIR:-$SGL_LOCAL_ROOT/$T/d0/tmp/calib}; mkdir -p "$CALIB_TDIR" && chmod 777 "$CALIB_TDIR" && echo on > "$CALIB_TDIR/ENABLE" \
    && echo "windows=${CALIB_NWIN:-1} steps=${CALIB_NSTEPS:-40}" > "$CALIB_TDIR/WINDOWS" \
    || { echo "$(ts) chain_env: cannot create $CALIB_TDIR"; CHAIN_RC=2; return 2 2>/dev/null || exit 2; }
  export CALIB_TDIR PD_BEFORE_STOP="$KS/calib_finalize.sh"
  # v3b (12-10): MOE_REC=1 -> SGLang expert distribution recorder on D (mode stat, circular buffer MOE_REC_BUF passes);
  # calib_window.sh starts/stops/dumps it around every profile window; dumps go to D /tmp/calib/expert (host-mapped).
  if [ "${MOE_REC:-0}" = 1 ]; then
    MOE_DEXTRA="--expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size ${MOE_REC_BUF:-2000}"
    CALIB_DENV="$CALIB_DENV SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/tmp/calib/expert"; mkdir -p "$CALIB_TDIR/expert" && chmod 777 "$CALIB_TDIR/expert"
    echo "moe_rec=on $MOE_DEXTRA dir=/tmp/calib/expert" >> "$R/aklr_arm.txt"
  fi
  echo "calib=on windows=${CALIB_NWIN:-1} steps=${CALIB_NSTEPS:-40} lcp=$CL trace_dir=$CALIB_TDIR site=$C_SITE sdk_so=[$C_SOS] fork=$C_FORK env=$CALIB_DENV" >> "$R/aklr_arm.txt"
fi
# 6th forced difference (found 12-04 smoke nax1): the AKLR image lacks fastokens (--tokenizer-backend fastokens -> ImportError in
# every engine); install the version the 1.0 nightly image ships (0.3.7) in every engine container before launch.
PRE='pip install -q fastokens==0.3.7 > /yihou/run/fastokens_install.log 2>&1 && '
PTS=${POINTS-$CONC}; [ "$CONC" = 0 ] && PTS=""   # conc 0 = smoke only: engines + router + smoke + aklr_check, no point
PD_IMG="$IMG" PD_RT_IMG="$NIGHTLY" PD_CLIENT_IMG="$CI" PD_ROUTER_KIND=sglrouter PD_RT_PPOL=sticky PD_RT_DPOL=power_of_two PD_RT_EXTRA="$X" \
PD_PRE="$PRE" PD_VOLS="$OV" PD_D_RWVOLS="$DRW" PD_D_VOLS="$DRO" PD_D_PRE="$DPRE" PD_CHECK="$KS/aklr_check.sh" PD_KEV=1 \
PD_HEALTH_TRIES=720 PD_P_SEF="" PD_GBS_D=256 PD_MR_D=1024 \
PD_TRITON_CACHE=$LT PD_GEM_DIR=$NFS/gem_0523 PD_GEM=1 PD_BOUNDED_REPLAY=1 PD_PIDHOST=0 PD_PID_OFFSET_p1=15000 PD_PID_OFFSET_p2=45000 PD_PID_OFFSET_d0=30000 PD_PID_OFFSET_d1=60000 \
PD_MODE=fast PD_XFER=mooncake PD_IB=${IB:-ionic_2} PD_MC_DISABLE_HIP=1 SPUR_JOB_ID=$JOB PD_POINTS="$PTS" PD_MR_P=512 \
PD_P_ENV="$E" \
PD_D_ENV="SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000 $E $AE $CALIB_DENV" \
PD_P_EXTRA="--mem-fraction-static 0.85 --swa-prefix-tails 2048 --chunked-prefill-size 32768 --enable-hierarchical-cache --hicache-ratio 1.5" \
PD_D_EXTRA="--mem-fraction-static 0.84 --swa-prefix-tails 0${MOE_DEXTRA:+ $MOE_DEXTRA}" ${CHAIN_RUNNER:-bash "$KS/s3_pd_2p1d4_8g.sh"} "$T" "$CONC"
CHAIN_RC=$?
# A dead/unhealthy engine, failed smoke or failed start must stop the pass (12-04 alf2: combined ran on after a startup death).
grep -qE "died during startup|not healthy|smoke failed|docker run .* failed|router start failed" "${RUN_LOG:-$R/s3.log}" 2>/dev/null && CHAIN_RC=${CHAIN_RC/#0/7}
