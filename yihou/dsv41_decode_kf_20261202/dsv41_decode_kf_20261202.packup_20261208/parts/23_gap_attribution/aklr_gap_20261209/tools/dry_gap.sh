#!/usr/bin/env bash
# dry_gap.sh <gap dir (layout of the NFS gap_20261209 dir)> : CPU dry run of the gap kit (kit_force_v3), no GPU, no node,
# no real docker. Sandbox /var/tmp/yihou/aklr_gap_20261209/dry_out/gap_<stamp>; docker / pgrep / spur_remote / curl stubbed;
# git real. Sections (extends tools/dry_force_v2.sh of aklr_force_20261208):
#  A. chain_env.sh CALIB=1 arms on / forces / overlay / p256: D gets the profiler mounts (build, hook, zzz pth at SITE, fork
#     SDK over every image SDK file) + LD_LIBRARY_PATH; on vs forces D docker run differs ONLY in the measured mount; P0/P1/
#     router identical to CALIB=0 (no profiler); CALIB=0 D has no profiler; ENABLE created; missing build -> refuse
#  B. real go_cru_aklr.sh arms on / forces with CALIB=1 on real clones (dry s3 = 8g): calib_window.sh started + stopped;
#     before-stop hook runs calib_finalize.sh (no window -> NO_WINDOW)
#  C. calib_finalize.sh on a fake finalized window: small files copied, sha256 list, FINALIZE.txt
#  D. calib_window.sh (curl/docker stubbed): fires only after 3 in-band polls at >= 5 scored min; one rank out of band
#     blocks; window_wall.txt after 4 closed ranks; D gone -> exit 2
#  E. calib_build.sh / calib_smoke.sh with a stub image build: archive sha check refuses a wrong tarball; image facts; smoke
#     mounts the fork over each SDK file
#  F. gap_pass.sh end to end (go_cru_aklr + calib scripts stubbed): order prep/build/smoke/on/forces/overlay, tags, measured
#     dirs, gap_attrib docker call (arms, pairs, mounts); overlay gate fail -> overlayb; startup death -> overlayb; reused
#     rid refused; arm failure still writes the table; p256 refused without P256_SRC
#  G. wait_gap.sh states done / fail / dead / running->done / STALL (exit 4) / "run_ab: STOP" alone not terminal
#  H. launch.sh command line;  I. hook v2 (calib_boot cmdline gate, steps 'ranks' field, env json);  J. test_gap_attrib.py
#     (python3 and python3.10) + kit copy of gap_attrib.py identical;  K. bash -n of every kit .sh; pd/test_chain_env.sh
# Exit 1 on any failure. Writes only inside the sandbox.
set -u
GD=${1:?gap dir}; KIT=$GD/kit_force_v3; FN=gap_20261209
TOOLS=$(cd "$(dirname "$0")" && pwd)
DR=/var/tmp/yihou/aklr_gap_20261209/dry_out/gap_$(date -u +%Y%m%d-%H%M%S); mkdir -p "$DR"; fail=0
ok() { echo "  ok   $*"; }; bad() { echo "  FAIL $*"; fail=1; }
chk() { if grep -q -- "$2" "$1"; then ok "$3"; else bad "$3 (no '$2' in $1)"; fi; }
nchk() { if grep -q -- "$2" "$1"; then bad "$3 (found '$2' in $1)"; else ok "$3"; fi; }
# --- stubs
mkdir -p "$DR/bin"
cat > "$DR/bin/docker" << 'EOF'
#!/usr/bin/env bash
# dry docker: image inspect ok; ps -> $DRY_PS_FILE contents; run: git-clone containers executed with /w -> the -v source;
# calib-build containers fake a build in the /lcp mount; else printed
echo "docker $*" >> "$DRY_DOCKER_LOG"
case $1 in
  image|pull|stop) exit 0 ;;
  ps) [ -n "${DRY_PS_FILE:-}" ] && cat "$DRY_PS_FILE" 2>/dev/null; exit 0 ;;
  run) w=""; l=""; args=("$@"); for ((i=0;i<${#args[@]};i++)); do [ "${args[$i]}" = -v ] && { [[ "${args[$((i+1))]}" == *:/w ]] && w=${args[$((i+1))]%:/w}; [[ "${args[$((i+1))]}" == *:/lcp ]] && l=${args[$((i+1))]%:/lcp}; }; done
       last=${args[-1]}; if [[ "$last" == *"git clone"* ]] && [ -n "$w" ]; then bash -ec "${last//\/w\//$w/}"; exit $?; fi
       if [[ "$*" == *calib-build* ]] && [ -n "$l" ]; then mkdir -p "$l/build/lib/rocprofiler-sdk"; : > "$l/build/lib/librocprofiler-sdk.so.1.5.0"
         ln -sfn librocprofiler-sdk.so.1.5.0 "$l/build/lib/librocprofiler-sdk.so.1"; echo "${DRY_SRC_SHA:-x}" > "$l/build/SOURCE_SHA256"; echo built > "$l/build/BUILD_OK"
         printf 'IMG_LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib\nSDK_SO_REAL=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1.3.5 /opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1.3.5 \nSITE=/opt/venv/lib/python3.12/site-packages\nROCM_VERSION=10.0.0\n' > "$l/image_facts.env"
         echo "BUILD DONE"; exit 0; fi
       if [[ "$*" == *calib-smoke* ]]; then echo "window PASS {}"; exit "${DRY_SMOKE_RC:-0}"; fi
       echo "DRY docker run (not executed)"; exit 0 ;;
esac
exit 0
EOF
printf '#!/bin/sh\nexit 1\n' > "$DR/bin/pgrep"
cat > "$DR/bin/spur_remote" << 'EOF'
#!/usr/bin/env bash
c="$*"; case $c in squeue*) echo RUNNING ;; "spur exec "*) eval "${c#spur exec * -- }" ;; *) echo "DRY_REMOTE $c" ;; esac
EOF
cat > "$DR/bin/curl" << 'EOF'
#!/usr/bin/env bash
# dry curl: metrics -> 4 decode series from $DRY_RUNNING ("30 30 30 30"); else a chat reply
if [[ "$*" == */metrics* ]]; then i=0; for v in ${DRY_RUNNING:-30 30 30 30}; do
  echo "sglang:num_running_reqs{dp_rank=\"$i\",engine_type=\"decode\",model_name=\"m\",moe_ep_rank=\"$i\",pp_rank=\"0\",tp_rank=\"$i\"} $v.0"; i=$((i+1)); done
  echo 'sglang:num_running_reqs{dp_rank="0",engine_type="prefill"} 3.0'; exit 0; fi
echo '{"choices":[1]}'
EOF
chmod +x "$DR/bin/"*
export PATH=$DR/bin:$PATH DRY_DOCKER_LOG=$DR/docker.log
# fake NFS / node
N=$DR/nfs; mkdir -p "$N"; cp -a "$GD" "$N/$FN"
export FORCE_DRY_NFS=$N FORCE_DRY_PDROOT=$DR/pd FORCE_DRY_RUNS=$DR/pd/runs FORCE_DRY_LT=$DR/lt/triton_cache GAP_DRY_OVL=$DR/ovl GAP_DRY_OVL_FB=$DR/ovl_fb LOC=$DR/loc SGL_LOCAL=$DR/sgl
mkdir -p "$FORCE_DRY_RUNS" "$LOC/models/DeepSeek-V4.1-Flash" "$SGL_LOCAL"
for i in $(seq -w 1 48); do : > "$LOC/models/DeepSeek-V4.1-Flash/m$i.safetensors"; done; echo 1 > "$LOC/models/DeepSeek-V4.1-Flash/.complete"
for o in "$GAP_DRY_OVL" "$GAP_DRY_OVL_FB"; do mkdir -p "$o/ab_overlay6"; printf '#!/bin/bash\necho GATE_PASS\n' > "$o/smoke_idx_0523_run.sh"
  printf 'ab_overlay6:/kfov6\nzz.pth:/opt/venv/lib/python3.12/site-packages/zz_kfov6_0523.pth\n' > "$o/mounts.txt"; : > "$o/zz.pth"; printf 'KFOV_OPS=smla\n' > "$o/env.txt"; done
B=$N/$FN/src/aklr_force_20261208.bundle
git clone -q --branch local/dsv41-all-20261205-045150 "$B" "$DR/src_on"
mdir() { case $1 in on) echo "$N/$FN/measured_rid6" ;; *) echo "$N/$FN/measured_merged" ;; esac; }
# fake calib build (as calib_build.sh leaves it)
CL=$DR/calib_lcp; mkdir -p "$CL/build/lib"; : > "$CL/build/lib/librocprofiler-sdk.so.1.5.0"; ln -sfn librocprofiler-sdk.so.1.5.0 "$CL/build/lib/librocprofiler-sdk.so.1"
echo ok > "$CL/build/BUILD_OK"
SO1=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_core/lib/librocprofiler-sdk.so.1.3.5; SO2=/opt/venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/librocprofiler-sdk.so.1.3.5
printf 'IMG_LD_LIBRARY_PATH=/img/lib\nSDK_SO_REAL=%s %s \nSITE=/opt/venv/lib/python3.12/site-packages\nFORK_SO=%s\n' "$SO1" "$SO2" "$CL/build/lib/librocprofiler-sdk.so.1.5.0" > "$CL/image_facts.env"
export CAL_LCP=$CL

echo "== A. chain_env.sh CALIB=1: on / forces / overlay / p256, and CALIB=0 on"
achain() {  # achain <label> <arm> <calib 0|1> [mdir]
  ( source "$KIT/env.sh"; OP=all; ARM=$2; DIS=$([ "$2" = overlay ] && echo none || echo 0); SRC=$DR/src_on; A=$DR/a.$1; R=$DR/r.$1; T=s16-dry$1; CONC=320; JOB=1
    KS=$KIT/pd; LT=$DR/lt; D=/sgl-workspace/sglang/python/sglang/srt; NIGHTLY=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
    CI=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; mkdir -p "$R"; AKLR_MDIR=${4:-}; CALIB=$3; OVL_DIR=$GAP_DRY_OVL; CHAIN_DRY_BUILD=1
    DRY_OUT=$DR/chain; export DRY_OUT; CHAIN_RUNNER="bash $KIT/pd/dry/dry_s3.sh"; source "$KIT/pd/chain_env.sh"; echo "CHAIN_RC=${CHAIN_RC:-}"
    cat "$DR/chain/s16-dry$1/s3.log" 2>/dev/null; cat "$R/aklr_arm.txt" ) > "$DR/A.$1.log" 2>&1
  grep '^DOCKER_RUN.*-d0 ' "$DR/A.$1.log" > "$DR/A.$1.d0"; for r in p0 p1 rt; do grep "^DOCKER_RUN.*-$r " "$DR/A.$1.log" > "$DR/A.$1.$r"; done
}
achain con on 1 "$(mdir on)"; achain cfs forces 1 "$(mdir forces)"; achain cov overlay 1; achain cp2 p256 1 "$(mdir forces)"; achain non on 0 "$(mdir on)"
for x in con cfs cov cp2; do
  chk "$DR/A.$x.d0" "$CL/build:/calib/build:ro" "$x: D mounts the fork build"
  chk "$DR/A.$x.d0" "kit_force_v3/calib/hook_pth:/calib/hook_pth:ro" "$x: D mounts hook v2"
  chk "$DR/A.$x.d0" "hook_pth/zzz_calib_boot.pth:/opt/venv/lib/python3.12/site-packages/zzz_calib_boot.pth:ro" "$x: zzz_calib_boot.pth in site-packages"
  chk "$DR/A.$x.d0" "librocprofiler-sdk.so.1.5.0:$SO1:ro" "$x: fork SDK over the core wheel SDK"
  chk "$DR/A.$x.d0" "librocprofiler-sdk.so.1.5.0:$SO2:ro" "$x: fork SDK over the devel wheel SDK"
  chk "$DR/A.$x.d0" "LD_LIBRARY_PATH=/calib/build/lib:/img/lib" "$x: D LD_LIBRARY_PATH = fork lib + image value"
  for r in p0 p1 rt; do nchk "$DR/A.$x.$r" "calib" "$x: $r has no profiler"; done
  [ -f "$SGL_LOCAL/s16-dry$x/d0/tmp/calib/ENABLE" ] && ok "$x: ENABLE in D /tmp/calib (host $SGL_LOCAL/s16-dry$x/d0/tmp/calib)" || bad "$x: no ENABLE"
  chk "$DR/A.$x.log" "^calib=on lcp=$CL trace_dir=$SGL_LOCAL/s16-dry$x/d0/tmp/calib" "$x: aklr_arm.txt records calib"
  chk "$DR/A.$x.log" "s3_pd_2p1d4_8g" "$x: runner 8g"
done
chk "$DR/A.con.d0" "export\\\\ LD_LIBRARY_PATH=/calib/build/lib:\\\\\${LD_LIBRARY_PATH:-}\\\\ \\\\&\\\\&\\\\ python3" "on: DPRE re-prepends /calib/build/lib after aklr.env, right before launch_server"
chk "$DR/A.cov.d0" "kfov6:ro" "overlay: overlay mounts kept"; nchk "$DR/A.cov.d0" "install_aklr" "overlay: no AKLR"
chk "$DR/A.cp2.d0" "AKLR_DISABLE=0" "p256: AKLR_DISABLE=0"; chk "$DR/A.cp2.d0" "measured_merged:/aklr_measured:ro" "p256: measured mount"
nchk "$DR/A.non.d0" "calib" "CALIB=0: D has no profiler mount/env"
tok() { tr ' ' '\n' < "$1"; }
tagn() { sed -e 's/drycon\|drycfs\|drynon/dryARM/g' -e 's#/a\.con:#/a.ARM:#; s#/a\.cfs:#/a.ARM:#; s#/a\.non:#/a.ARM:#'; }
diff <(tok "$DR/A.con.d0" | tagn) <(tok "$DR/A.cfs.d0" | tagn) > "$DR/A.on-forces.diff"
exp=$(printf '%s\n' "$N/$FN/measured_rid6:/aklr_measured:ro" "$N/$FN/measured_merged:/aklr_measured:ro")
[ "$(grep -E '^[<>] ' "$DR/A.on-forces.diff" | cut -c3-)" = "$exp" ] && ok "CALIB=1 D docker run on vs forces: only the measured mount differs" || bad "on vs forces: $DR/A.on-forces.diff"
for r in p0 p1 rt; do diff <(tagn < "$DR/A.con.$r") <(tagn < "$DR/A.non.$r") > /dev/null && ok "$r identical CALIB=1 vs CALIB=0" || bad "$r differs CALIB 1/0"; done
diff <(tok "$DR/A.con.d0" | tagn) <(tok "$DR/A.non.d0" | tagn) | grep -E '^[<>]' > "$DR/A.calib-vs-none.diff"
nl=$(grep -c '^<' "$DR/A.calib-vs-none.diff"); nr=$(grep -c '^>' "$DR/A.calib-vs-none.diff")
{ [ "$nr" = 0 ] && ! grep -vqE 'calib|LD_LIBRARY_PATH|^< -v$|^< -e$|^< &&$|^< export$' "$DR/A.calib-vs-none.diff"; } \
  && ok "D CALIB=1 vs CALIB=0: only added profiler tokens ($nl), nothing removed" || bad "D CALIB 1 vs 0 differs beyond profiler tokens: $DR/A.calib-vs-none.diff"
( source "$KIT/env.sh"; OP=all; ARM=on; DIS=0; SRC=$DR/src_on; A=$DR/a.nb; R=$DR/r.nb; T=s16-drynb; CONC=320; JOB=1; KS=$KIT/pd; LT=$DR/lt
  D=x; NIGHTLY=x; CI=x; mkdir -p "$R"; AKLR_MDIR=$(mdir on); CALIB=1; CALIB_LCP=$DR/nobuild; DRY_OUT=$DR/chain; export DRY_OUT
  CHAIN_RUNNER="bash $KIT/pd/dry/dry_s3.sh"; source "$KIT/pd/chain_env.sh"; echo "CHAIN_RC=$CHAIN_RC" ) > "$DR/A.nobuild.log" 2>&1
chk "$DR/A.nobuild.log" "CALIB=1 but no calib build" "CALIB=1 without a build refuses"; nchk "$DR/A.nobuild.log" "DOCKER_RUN" "  ... and starts no engine"

echo "== B. real go_cru_aklr.sh on / forces, CALIB=1 (setsid; pollers killed by PGID after)"
for ARM in on forces; do tg=dg$ARM; tg=${tg:0:6}
  setsid env SRC=$DR/src_on AKLR_MDIR=$(mdir $ARM) CALIB=1 POLL_S=1 CHAIN_RUNNER="bash $KIT/pd/dry/dry_s3.sh" DRY_OUT=$DR/goc \
    bash "$KIT/pd/go_cru_aklr.sh" 1 "$tg" all "$ARM" 320 > "$DR/B.$ARM.log" 2>&1 &
  pg=$!; wait $pg; rc=$?; kill -- -"$pg" 2> /dev/null
  [ $rc = 0 ] && ok "go_cru_aklr $ARM rc=0" || bad "go_cru_aklr $ARM rc=$rc ($DR/B.$ARM.log)"
  RD=$FORCE_DRY_RUNS/s16-$tg-2p1d4-stickyp2-mr1024-m085d084
  chk "$DR/B.$ARM.log" "calib_window.sh pid" "$ARM: calib_window.sh started"; chk "$RD/calib_window.log" "calib_window: run s16-$tg" "$ARM: calib_window.log written"
  chk "$RD/aklr_arm.txt" "^calib=on" "$ARM: calib on in aklr_arm.txt"; chk "$RD/aklr_arm.txt" "measured_dir=$(mdir $ARM)" "$ARM: measured dir"
  chk "$DR/goc/s16-$tg-2p1d4-stickyp2-mr1024-m085d084/s3.log" "before-stop hook .*calib_finalize.sh" "$ARM: s3 8g ran the before-stop hook"
  [ -f "$DR/goc/s16-$tg-2p1d4-stickyp2-mr1024-m085d084/calib/NO_WINDOW" ] && ok "$ARM: finalize without a window -> NO_WINDOW" || bad "$ARM: no NO_WINDOW"
done

echo "== C. calib_finalize.sh on a fake finalized window"
TD=$DR/C/tdir; RUNC=$DR/C/run; mkdir -p "$TD" "$RUNC"; touch "$TD/start_window"
for p in 11 12 13 14; do echo "1 window closed reason=steps" > "$TD/calib-$p.log"; echo '{}' > "$TD/steps-$p.json"; echo '{}' > "$TD/trace-$p.json"; : > "$TD/finalized-$p"; done
echo "fire=2026-12-09T10:00:00Z" > "$TD/window_wall.txt"
CALIB_TDIR=$TD bash "$KIT/pd/calib_finalize.sh" "$RUNC" s16-x > "$DR/C.log" 2>&1
[ "$(wc -l < "$RUNC/calib/SHA256SUMS")" = 8 ] && ok "SHA256SUMS: 4 traces + 4 steps" || bad "SHA256SUMS ($RUNC/calib)"
[ -f "$RUNC/calib/steps-11.json" ] && [ -f "$RUNC/calib/window_wall.txt" ] && [ ! -e "$RUNC/calib/trace-11.json" ] && ok "steps/logs/window_wall copied to the run dir, traces not" || bad "copy set"
chk "$RUNC/calib/FINALIZE.txt" "finalized=4 windows=4" "FINALIZE.txt 4/4"; [ -e "$TD/finalize" ] && ok "finalize touched" || bad "finalize not touched"

echo "== D. calib_window.sh (POLL_S=1)"
WR=$DR/D/s16-w-2p1d4; WT=$DR/D/td; mkdir -p "$WR-c320/bench" "$WT"; echo "yihou-dsv41-s16-w-2p1d4-d0" > "$DR/D/ps"
printf '[realtime 06:10 profiling]\n' > "$WR-c320/bench/client.log"
( for p in 1 2 3 4; do sleep 5; echo "x window closed reason=steps" > "$WT/calib-$p.log"; done ) &
DRY_PS_FILE=$DR/D/ps DRY_RUNNING="22 34 30 25" POLL_S=1 timeout 60 bash "$KIT/pd/calib_window.sh" "$WR" "$WT" 320 > "$DR/D1.log" 2>&1; rc=$?
[ $rc = 0 ] && [ "$(grep -c 'streak=' "$DR/D1.log")" = 3 ] && [ -e "$WT/start_window" ] && ok "in band 22-34 at 6 min: fires on the 3rd poll, rc 0" || bad "fire ($DR/D1.log rc=$rc)"
chk "$WT/window_wall.txt" "^ranks_closed=4" "window_wall.txt after 4 closed ranks"; chk "$WT/window_wall.txt" "^band=strict" "band strict recorded"
WT2=$DR/D/td2; mkdir -p "$WT2"
DRY_PS_FILE=$DR/D/ps DRY_RUNNING="22 34 30 41" POLL_S=1 MAX_S=6 timeout 30 bash "$KIT/pd/calib_window.sh" "$WR" "$WT2" 320 > "$DR/D2.log" 2>&1; rc=$?
[ $rc = 3 ] && [ ! -e "$WT2/start_window" ] && ok "one rank at 41 (> 34): no fire in 6 polls (MAX_S=6 -> exit 3)" || bad "out-of-band ($DR/D2.log rc=$rc)"
printf '[realtime 13:10 profiling]\n' > "$WR-c320/bench/client.log"; WT3=$DR/D/td3; mkdir -p "$WT3"
( sleep 4; for p in 1 2 3 4; do echo "x window closed" > "$WT3/calib-$p.log"; done ) &
DRY_PS_FILE=$DR/D/ps DRY_RUNNING="21 40 30 39" POLL_S=1 timeout 60 bash "$KIT/pd/calib_window.sh" "$WR" "$WT3" 320 > "$DR/D3.log" 2>&1; rc=$?
[ $rc = 0 ] && grep -q '^band=relaxed' "$WT3/window_wall.txt" && ok "13 scored min: relaxed band 21-40 fires" || bad "relaxed ($DR/D3.log rc=$rc)"
printf '[realtime 02:00 profiling]\n' > "$WR-c320/bench/client.log"; WT4=$DR/D/td4; mkdir -p "$WT4"
( sleep 3; : > "$DR/D/ps" ) &
DRY_PS_FILE=$DR/D/ps POLL_S=1 timeout 60 bash "$KIT/pd/calib_window.sh" "$WR" "$WT4" 320 > "$DR/D4.log" 2>&1; rc=$?
[ $rc = 2 ] && [ ! -e "$WT4/start_window" ] && ok "2 scored min: no fire; D container gone -> exit 2" || bad "D gone ($DR/D4.log rc=$rc)"

echo "== E. calib_build.sh / calib_smoke.sh (stub image build)"
KE=$DR/kit_e; cp -a "$KIT" "$KE"; ST=$DR/stage; mkdir -p "$ST/x"; echo hello > "$ST/x/f"; tar -czf "$ST/rocprof-sdk-src.tar.gz" -C "$ST/x" .
SH=$(sha256sum "$ST/rocprof-sdk-src.tar.gz" | cut -d' ' -f1); echo "$SH  rocprof-sdk-src.tar.gz" > "$KE/calib/stage.SHA256"
GAP_DRY_CALSTAGE=$ST DRY_SRC_SHA=$SH bash "$KE/calib/node/calib_build.sh" "$DR/lcp_e" > "$DR/E1.log" 2>&1; rc=$?
[ $rc = 0 ] && grep -q '^FORK_SO=.*librocprofiler-sdk.so.1.5.0$' "$DR/lcp_e/image_facts.env" && ok "build: sha ok, extracted, image_facts.env + FORK_SO" || bad "build ($DR/E1.log rc=$rc)"
chk "$DR/docker.log" "run --rm --ulimit core=0 --name yihou-dsv41-aklr-calib-build-.* -v $ST:/stage:ro -v $DR/lcp_e:/lcp -v $KE/calib:/kitcal:ro .*--entrypoint bash lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45e.* /kitcal/node/in_container_build.sh" "build container: AKLR image, mounts, script"
[ -f "$DR/lcp_e/src-${SH:0:16}/.extracted" ] && ok "source extracted to src-<digest16>" || bad "not extracted"
GAP_DRY_CALSTAGE=$ST DRY_SRC_SHA=$SH bash "$KE/calib/node/calib_build.sh" "$DR/lcp_e" > "$DR/E2.log" 2>&1; chk "$DR/E2.log" "calib_build: present" "second call: idempotent"
echo "0000  rocprof-sdk-src.tar.gz" > "$KE/calib/stage.SHA256"
GAP_DRY_CALSTAGE=$ST bash "$KE/calib/node/calib_build.sh" "$DR/lcp_e2" > "$DR/E3.log" 2>&1; rc=$?
[ $rc != 0 ] && grep -q "sha256 .* != 0000" "$DR/E3.log" && ok "wrong archive sha -> refuse" || bad "sha refusal ($DR/E3.log)"
bash "$KIT/calib/node/calib_smoke.sh" "$DR/lcp_e" 7 > "$DR/E4.log" 2>&1; rc=$?
[ $rc = 0 ] && ok "smoke rc 0 (stub PASS)" || bad "smoke rc=$rc"
L=$(grep 'calib-smoke' "$DR/docker.log" | tail -1); echo "$L" > "$DR/E4.cmd"
chk "$DR/E4.cmd" "librocprofiler-sdk.so.1.5.0:$SO1:ro" "smoke: fork over core SDK"; chk "$DR/E4.cmd" "librocprofiler-sdk.so.1.5.0:$SO2:ro" "smoke: fork over devel SDK"
chk "$DR/E4.cmd" "ROCR_VISIBLE_DEVICES=7" "smoke: one GPU (7)"; chk "$DR/E4.cmd" "LD_LIBRARY_PATH=/lcp/build/lib:/opt/venv" "smoke: LD path"
DRY_SMOKE_RC=1 bash "$KIT/calib/node/calib_smoke.sh" "$DR/lcp_e" 7 > "$DR/E5.log" 2>&1; [ $? != 0 ] && ok "smoke FAIL propagates" || bad "smoke fail not propagated"

echo "== F. gap_pass.sh end to end (go_cru_aklr + calib scripts stubbed)"
K2=$DR/kit_f; cp -a "$KIT" "$K2"
cat > "$K2/pd/go_cru_aklr.sh" << 'EOF'
#!/bin/bash
# stub: records the call, fakes a run dir + bench json + a finalized calib dir; FAIL_ARM=<arm> fails, DIE_OVL=1 dies at startup in overlay
JOB=$1; NODE=$2; OP=$3; ARM=$4; CONC=$5; KS=$(cd "$(dirname "$0")" && pwd); source "$KS/../env.sh"
echo "CALL arm=$ARM tag=$NODE SRC=${SRC:-} AKLR_MDIR=${AKLR_MDIR:-} OVL_DIR=${OVL_DIR:-} CALIB=${CALIB:-} CALIB_LCP=${CALIB_LCP:-}" >> "$RES/pd/stub_calls.txt"
T=s16-$NODE-2p1d4-stickyp2-mr1024-m085d084; mkdir -p "$FORCE_DRY_RUNS/$T"
[ "$ARM" = "${FAIL_ARM:-}" ] && exit 7
if [ "$ARM" = overlay ] && [ "${DIE_OVL:-0}" = 1 ] && [ "${OVL_DIR:-}" = "$GAP_DRY_OVL" ]; then echo "yihou-dsv41-$T-d0 died during startup" > "$FORCE_DRY_RUNS/$T/s3.log"; exit 4; fi
mkdir -p "$FORCE_DRY_RUNS/$T-c320/bench" "$SGL_LOCAL_ROOT/$T/d0/tmp/calib"
echo "arm=$ARM" > "$FORCE_DRY_RUNS/$T/aklr_arm.txt"; echo '{}' > "$FORCE_DRY_RUNS/$T-c320/bench/inferencex_result.json"
echo "fire=x" > "$SGL_LOCAL_ROOT/$T/d0/tmp/calib/window_wall.txt"; echo '{}' > "$SGL_LOCAL_ROOT/$T/d0/tmp/calib/trace-1.json"; exit 0
EOF
printf '#!/bin/bash\necho "STUB calib_build $*" >> "$RES/pd/stub_calls.txt"; exit ${DRY_BUILD_RC:-0}\n' > "$K2/calib/node/calib_build.sh"
printf '#!/bin/bash\necho "STUB calib_smoke $*" >> "$RES/pd/stub_calls.txt"; mkdir -p "$1/out/smoke-x"; echo s > "$1/out/smoke-x/smoke.log"; exit ${DRY_SMOKE_RC:-0}\n' > "$K2/calib/node/calib_smoke.sh"
RS=$LOC/results_gap_20261209
bash "$K2/gap_pass.sh" 1 77 > "$DR/F1.log" 2>&1; rc=$?
[ $rc = 0 ] && ok "gap_pass rc=0" || bad "gap_pass rc=$rc ($DR/F1.log)"
chk "$RS/gap_pass_r77.log" "GAP_PASS_DONE rid=77 overlay_ran=1" "DONE marker"
chk "$RS/gap_pass_r77.log" "checkout on: head 648f7597aacf9d247d7300a2e364d95a12c4a883 origin/main 13fecdce" "on clone verified (merge 648f7597)"
chk "$RS/gap_pass_r77.log" "sha256 ok" "measured dirs sha256 verified"; chk "$RS/gap_pass_r77.log" "calib smoke PASS" "smoke gate passed"
C=$RS/pd/stub_calls.txt
[ "$(grep -oE '^(STUB calib_[a-z]+|CALL arm=[a-z0-9]+ tag=[a-z0-9]+)' "$C" | tr '\n' ' ')" = "STUB calib_build STUB calib_smoke CALL arm=on tag=gn77 CALL arm=forces tag=gs77 CALL arm=overlay tag=gk77 " ] \
  && ok "order build, smoke, on/gn77, forces/gs77, overlay/gk77" || bad "calls: $(cat "$C")"
chk "$C" "arm=on tag=gn77 SRC=$LOC/src/gap_r77.on AKLR_MDIR=$LOC/gap_20261209/r77/measured_rid6 OVL_DIR= CALIB=1 CALIB_LCP=$CL\$" "on: checkout + measured_rid6, CALIB=1"
chk "$C" "arm=forces tag=gs77 SRC=$LOC/src/gap_r77.on AKLR_MDIR=$LOC/gap_20261209/r77/measured_merged OVL_DIR= CALIB=1" "forces: same checkout + measured_merged"
chk "$C" "arm=overlay tag=gk77 SRC= AKLR_MDIR= OVL_DIR=$GAP_DRY_OVL CALIB=1" "overlay: OVL_DIR idx2 (dry), CALIB=1"
chk "$C" "STUB calib_smoke $CL 7" "smoke on GPU 7"
chk "$DR/docker.log" "-v $SGL_LOCAL/s16-gn77-2p1d4-stickyp2-mr1024-m085d084/d0/tmp/calib:/c/on:ro" "gap_attrib mounts arm on's trace dir"
chk "$DR/docker.log" "gap_attrib.py --arm on=/c/on --run on=/n/s16-gn77-2p1d4-stickyp2-mr1024-m085d084 --arm forces=/c/forces --run forces=/n/s16-gs77-2p1d4-stickyp2-mr1024-m085d084 --arm overlay=/c/overlay --run overlay=/n/s16-gk77-2p1d4-stickyp2-mr1024-m085d084 --pairs on:overlay,on:forces,forces:overlay --bs 21-40 --out /o/gap.r77" "gap_attrib: arms on/forces/overlay, pairs, bs 21-40"
chk "$DR/docker.log" "compare.py on=/n/s16-gn77-2p1d4-stickyp2-mr1024-m085d084-c320/bench/inferencex_result.json forces=/n/s16-gs77-2p1d4-stickyp2-mr1024-m085d084-c320/bench/inferencex_result.json overlay=" "AgentX compare on/forces/overlay"
chk "$DR/docker.log" "pass_criteria.py on=/n/s16-gn77-2p1d4-stickyp2-mr1024-m085d084 forces=/n/s16-gs77-2p1d4-stickyp2-mr1024-m085d084\$" "pass criteria on the 2 AKLR arms"
[ -f "$RS/pd/all.r77.gap.md" ] && ok "summary all.r77.gap.md written" || bad "no summary"
[ -d "$N/$FN/results" ] && ok "sync_results -> \$FNFS/results/<host> (\$FNFS = $FN)" || bad "no \$FNFS/results"
[ -e "$GD/results" ] && bad "gap_pass wrote into the source gap dir" || ok "nothing written into the source gap dir"
bash "$K2/gap_pass.sh" 1 77 > "$DR/F2.log" 2>&1; rc=$?
[ $rc != 0 ] && grep -q "GAP_PASS_FAIL REFUSE" "$RS/gap_pass_r77.log" && ok "reused rid refused" || bad "reused rid not refused"
: > "$C"; printf '#!/bin/bash\necho GATE_FAIL\nexit 1\n' > "$GAP_DRY_OVL/smoke_idx_0523_run.sh"
bash "$K2/gap_pass.sh" 1 78 > "$DR/F3.log" 2>&1; rc=$?
[ $rc = 0 ] && grep -q "arm=overlay tag=gb78 .*OVL_DIR=$GAP_DRY_OVL_FB" "$C" && ! grep -q "tag=gk78" "$C" && ok "idx2 gate fails -> overlayb gb78 with the fallback dir" || bad "gate fallback ($DR/F3.log)"
chk "$DR/docker.log" "--arm overlayb=/c/overlayb .*--pairs on:overlayb,on:forces,forces:overlayb" "gap_attrib pairs use overlayb"
printf '#!/bin/bash\necho GATE_PASS\n' > "$GAP_DRY_OVL/smoke_idx_0523_run.sh"; : > "$C"
DIE_OVL=1 bash "$K2/gap_pass.sh" 1 79 > "$DR/F4.log" 2>&1; rc=$?
[ $rc = 0 ] && grep -q "tag=gk79 .*OVL_DIR=$GAP_DRY_OVL " "$C" && grep -q "tag=gb79 .*OVL_DIR=$GAP_DRY_OVL_FB" "$C" && ok "overlay dies at startup -> rerun gb79 with the fallback" || bad "startup-death fallback ($DR/F4.log)"
: > "$C"; FAIL_ARM=forces bash "$K2/gap_pass.sh" 1 80 > "$DR/F5.log" 2>&1; rc=$?
[ $rc != 0 ] && grep -q "GAP_PASS_FAIL arm on/forces" "$RS/gap_pass_r80.log" && [ -f "$RS/pd/all.r80.gap.md" ] && ! grep -q "tag=gk80" "$C" \
  && ok "forces fails -> FAIL marker, table of arm on written, no overlay" || bad "arm failure ($DR/F5.log)"
DRY_SMOKE_RC=1 bash "$K2/gap_pass.sh" 1 81 > "$DR/F6.log" 2>&1; rc=$?
[ $rc != 0 ] && grep -q "GAP_PASS_FAIL calib smoke did not PASS" "$RS/gap_pass_r81.log" && ! grep -q "tag=gn81" "$C" && ok "smoke FAIL -> no arm runs" || bad "smoke gate ($DR/F6.log)"
bash "$K2/gap_pass.sh" 1 82 "prep p256" > "$DR/F7.log" 2>&1; rc=$?
[ $rc != 0 ] && grep -q "step p256 needs P256_SRC" "$RS/gap_pass_r82.log" && ok "p256 without P256_SRC/MDIR refused in preflight" || bad "p256 preflight"

echo "== G. wait_gap.sh"
export SPUR_REMOTE=$DR/bin/spur_remote
mkdir -p "$RS"; echo "x GAP_PASS_DONE" > "$RS/gap_pass_r90.log"; echo 1 > "$RS/gap_pass_r90.pid"
timeout 60 bash "$KIT/wait_gap.sh" 1 90 1 > "$DR/G1.log" 2>&1; [ $? = 0 ] && ok "DONE -> exit 0" || bad "G1"
timeout 60 bash "$KIT/wait_gap.sh" 1 77 1 > "$DR/G2.log" 2>&1; [ $? = 1 ] && ok "rid 77 last marker FAIL (refused rerun) -> exit 1" || bad "G2"
echo "x running" > "$RS/gap_pass_r91.log"; sh -c 'exit 0' & dp=$!; wait $dp; echo $dp > "$RS/gap_pass_r91.pid"
timeout 60 bash "$KIT/wait_gap.sh" 1 91 1 > "$DR/G3.log" 2>&1; [ $? = 2 ] && ok "dead pid, no marker -> exit 2" || bad "G3"
sleep 300 & lp=$!; echo $lp > "$RS/gap_pass_r92.pid"; echo "x run_ab: STOP, arm overlay failed" > "$RS/gap_pass_r92.log"
( sleep 4; echo "x GAP_PASS_DONE rid=92" >> "$RS/gap_pass_r92.log" ) &
timeout 60 bash "$KIT/wait_gap.sh" 1 92 1 > "$DR/G4.log" 2>&1; rc=$?
[ $rc = 0 ] && grep -q running "$DR/G4.log" && ok "'run_ab: STOP' alone keeps polling (overlay fallback) -> DONE exit 0" || bad "G4 rc=$rc"
echo $lp > "$RS/gap_pass_r93.pid"; echo "x running" > "$RS/gap_pass_r93.log"
STALL_S=3 timeout 60 bash "$KIT/wait_gap.sh" 1 93 1 > "$DR/G5.log" 2>&1; [ $? = 4 ] && grep -q "^STALL" "$DR/G5.log" && ok "no log growth -> exit 4 STALL" || bad "G5"
echo $lp > "$RS/gap_pass_r94.pid"; echo "x running" > "$RS/gap_pass_r94.log"; mkdir -p "$CL/logs"
( for i in 1 2 3 4 5 6 7 8; do echo "[ 50%] Building CXX $i" >> "$CL/logs/build-jsontool.log"; sleep 1; done ) &
t=$(date +%s); STALL_S=4 timeout 60 bash "$KIT/wait_gap.sh" 1 94 1 > "$DR/G6.log" 2>&1; rc=$?; el=$(( $(date +%s) - t ))
[ $rc = 4 ] && [ $el -ge 11 ] && ok "calib build log growth keeps the waiter alive (exit 4 after ${el}s)" || bad "G6 rc=$rc el=$el"
kill "$lp"

echo "== H. launch.sh"
printf '#!/bin/sh\necho "DRY_REMOTE $*"\n' > "$DR/bin/spur_print"; chmod +x "$DR/bin/spur_print"
SPUR_REMOTE=$DR/bin/spur_print bash "$KIT/launch.sh" 123 gap_pass.sh 123 15 > "$DR/H.log" 2>&1
grep -qF "kit=kit_force_v3\ \&\&\ cp\ -r\ $N/$FN/\\\$kit" "$DR/H.log" && ok "launch copies \$FNFS/kit_force_v3 from $FN" || bad "launch kit path ($DR/H.log)"
grep -qF "gap_pass.sh\ 123\ 15" "$DR/H.log" && ok "launch passes args" || bad "launch args"

echo "== I. hook v2"
H=$KIT/calib/hook_pth
python3 -I -c "import json;d=json.load(open('$H/calib_env.json'));assert d['CALIB_STEPS']=='40' and 'AITER_LOG_TUNED_CONFIG' in d" && ok "calib_env.json CALIB_STEPS 40" || bad "calib_env.json"
[ "$(cat "$H/zzz_calib_boot.pth")" = 'import sys; sys.path.insert(0, "/calib/hook_pth") if "/calib/hook_pth" not in sys.path else None; import calib_boot' ] && ok "zzz_calib_boot.pth content = v1 zz_calib_boot.pth" || bad "pth"
mkdir -p "$DR/I"; sed -e 's#^_CFG = .*#_CFG = "/nonexistent/calib_env.json"#' "$H/calib_boot.py" > "$DR/I/cb.py"
printf 'import sys; sys.path.insert(0, "%s"); import cb; print("gate", cb._cmdline_ok())\n' "$DR/I" > "$DR/I/sglang_probe.py"; cp "$DR/I/sglang_probe.py" "$DR/I/plain_probe.py"
[ "$(PYTHONDONTWRITEBYTECODE=1 python3 -I "$DR/I/sglang_probe.py")" = "gate True" ] && ok "cmdline with 'sglang' -> hook allowed" || bad "gate sglang"
[ "$(PYTHONDONTWRITEBYTECODE=1 python3 -I "$DR/I/plain_probe.py")" = "gate False" ] && ok "cmdline without sglang/multiprocessing (e.g. pip, install step) -> hook skipped" || bad "gate plain"
[ "$(PYTHONDONTWRITEBYTECODE=1 python3 -I -c "import sys; sys.path.insert(0, '$DR/I'); import cb; print(cb._cmdline_ok())" --multiprocessing-fork)" = True ] && ok "spawned rank (--multiprocessing-fork, as v200c2 calib-31326.log argv) -> allowed" || bad "gate mp"
grep -q '"ranks": st\["ranks"\]' "$H/calib_site.py" && grep -q 'for _k in ("gpu_id"' "$H/calib_site.py" && ok "calib_site records ranks (gpu_id ...)" || bad "ranks field"
diff <(sed -e 's/, "ranks": {}}/}/' "$H/calib_site.py" | grep -v '"ranks": st\["ranks"\]\|for _k in ("gpu_id"\|_v = getattr(self, _k\|isinstance(_v, int)\|st\["ranks"\]\[_k\] = _v') \
     "$TOOLS/../../dsv41_decode_kf_20261202.packup_20261204/parts/1_measure/scripts/calibprof/hook_pth/calib_site.py" > "$DR/I/site.diff" \
  && ok "calib_site.py = v1 apart from the ranks lines" || bad "calib_site differs beyond ranks ($DR/I/site.diff)"

echo "== J. analyzer"
cmp -s "$TOOLS/gap_attrib.py" "$KIT/calib/analysis/gap_attrib.py" && ok "kit calib/analysis/gap_attrib.py = tools/gap_attrib.py" || bad "kit gap_attrib differs from tools/"
V=${V200C2:-/var/tmp/yihou/aklr_gap_20261209/v200c2}
for py in python3 /usr/bin/python3.10; do
  PYTHONDONTWRITEBYTECODE=1 $py -I "$TOOLS/test_gap_attrib.py" "$DR/J_$(basename $py)" $( [ -f "$V/trace-31326.json" ] && echo "$V") > "$DR/J.$(basename $py).log" 2>&1 \
    && ok "test_gap_attrib.py ($($py --version 2>&1)): $(grep -c '  ok' "$DR/J.$(basename $py).log") checks ok" || bad "test_gap_attrib.py with $py ($DR/J.$(basename $py).log)"
done

echo "== K. syntax + kit chain test"
for f in $(find "$KIT" -name '*.sh'); do bash -n "$f" || bad "bash -n $f"; done; ok "bash -n on $(find "$KIT" -name '*.sh' | wc -l) kit scripts"
for f in $(find "$KIT" -name '*.py'); do python3 -I -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$f" || bad "py parse $f"; done; ok "python parse on $(find "$KIT" -name '*.py' | wc -l) kit .py files"
( cd "$DR" && bash "$KIT/pd/test_chain_env.sh" ) > "$DR/K.chain_env.log" 2>&1 && ok "pd/test_chain_env.sh (arms off/on/native/overlay, runner 8g) ALL OK" || bad "pd/test_chain_env.sh ($DR/K.chain_env.log)"
echo; echo "sandbox $DR"; [ $fail = 0 ] && echo "ALL OK" || { echo "FAILURES"; exit 1; }
