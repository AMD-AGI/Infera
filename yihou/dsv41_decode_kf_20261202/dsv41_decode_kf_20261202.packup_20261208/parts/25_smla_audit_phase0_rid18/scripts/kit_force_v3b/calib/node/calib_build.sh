#!/usr/bin/env bash
# calib_build.sh [lcp=$CAL_LCP]  (node host side; called by gap_pass.sh step calib_build; blocking, CPU only)
# Builds the team-calibrated rocprofiler-sdk fork (json-tool) INSIDE the AKLR run image ($IMG, SGLang 0.5.23) from the
# staged source of part 1_measure ($CAL_STAGE/rocprof-sdk-src.tar.gz, sha256 cf0f8e17...af61), into <lcp>/build, and
# writes <lcp>/image_facts.env (image LD_LIBRARY_PATH, every librocprofiler-sdk.so.1 the image has (real paths) =
# the bind-mount targets for the fork SDK, site-packages dir, ROCm version) that pd/chain_env.sh and calib_smoke.sh read.
# Idempotent: exits 0 at once if the build verifies (see verified()). v3b: flock on <lcp>/build.lock; --cpu-shares 256
# (BUILD_CPU_SHARES) so a build next to a running pass yields CPU to it; JOBS (default 32) is the make parallelism.
# Writes only under <lcp> (node-local yihou dir). Container yihou-dsv41-aklr-calib-build-<stamp> (--rm). Never deletes.
set -uo pipefail
K=$(cd "$(dirname "$0")/../.." && pwd); source "$K/env.sh"
LCP=${1:-$CAL_LCP}; JOBS=${JOBS:-32}
case "$LCP" in *yihou*) ;; *) say "calib_build: LCP $LCP not in a yihou dir"; exit 1 ;; esac
mkdir -p "$LCP/logs"
WANT=$(cut -d' ' -f1 "$K/calib/stage.SHA256")
# v3b: one builder at a time (calib_build_only.sh may still run when gap_pass.sh reaches calib_build: the second caller
# waits for the lock, then finds the verified build). Lock file is node-local under <lcp>.
exec 9> "$LCP/build.lock"; flock 9 || { say "calib_build: flock failed"; exit 1; }
# verified = BUILD_OK + image_facts.env (SDK_SO_REAL + FORK_SO lines) + SOURCE_SHA256 of this archive + the fork .so exists
verified() {
  [ -f "$LCP/build/BUILD_OK" ] && [ -f "$LCP/image_facts.env" ] && [ "$(cat "$LCP/build/SOURCE_SHA256" 2>/dev/null)" = "$WANT" ] \
    && grep -q '^SDK_SO_REAL=/' "$LCP/image_facts.env" && grep -q '^FORK_SO=/' "$LCP/image_facts.env" \
    && [ -f "$(grep -m1 '^FORK_SO=' "$LCP/image_facts.env" | cut -d= -f2-)" ]
}
if verified; then say "calib_build: verified build present ($LCP/build, source $WANT; $(grep -m1 '^FORK_SO=' "$LCP/image_facts.env"))"; exit 0; fi
[ -e "$LCP/build" ] && [ "$(cat "$LCP/build/SOURCE_SHA256" 2>/dev/null)" != "$WANT" ] && [ -f "$LCP/build/SOURCE_SHA256" ] && {
  say "calib_build: $LCP/build was made from another archive; use another CAL_LCP"; exit 1; }
GOT=$(sha256sum "$CAL_STAGE/rocprof-sdk-src.tar.gz" | cut -d' ' -f1)
[ "$GOT" = "$WANT" ] || { say "calib_build: source archive sha256 $GOT != $WANT"; exit 1; }
SUB=src-${WANT:0:16}
if [ ! -f "$LCP/$SUB/.extracted" ]; then
  mkdir -p "$LCP/$SUB" && tar -xzf "$CAL_STAGE/rocprof-sdk-src.tar.gz" -C "$LCP/$SUB" && echo "$WANT" > "$LCP/$SUB/.extracted" \
    || { say "calib_build: extract failed"; exit 1; }
fi
say "calib_build: building in $IMG (log $LCP/logs/build.log)"; t0=$(date +%s)
docker run --rm --ulimit core=0 --cpu-shares "${BUILD_CPU_SHARES:-256}" --name "yihou-dsv41-aklr-calib-build-$(stamp)" ${JOB:+--label spur_job_id=$JOB} --network host \
  -v "$CAL_STAGE:/stage:ro" -v "$LCP:/lcp" -v "$K/calib:/kitcal:ro" -e JOBS="$JOBS" -e LCP_HOST="$LCP" -e SRC_SUB="$SUB" -e SRC_SHA256="$WANT" \
  --entrypoint bash "$IMG" /kitcal/node/in_container_build.sh > "$LCP/logs/build.log" 2>&1; rc=$?
say "calib_build: rc=$rc after $(( $(date +%s) - t0 )) s; $(tail -1 "$LCP/logs/build.log")"
[ "$rc" = 0 ] && [ -f "$LCP/build/BUILD_OK" ] && [ -f "$LCP/image_facts.env" ] || { tail -20 "$LCP/logs/build.log"; exit 1; }
FORK=$(readlink -f "$LCP/build/lib/librocprofiler-sdk.so.1")
[ -f "$FORK" ] || { say "calib_build: no fork librocprofiler-sdk.so.1 in $LCP/build/lib"; exit 1; }
grep -q '^SDK_SO_REAL=/' "$LCP/image_facts.env" || { say "calib_build: image has no librocprofiler-sdk.so.1 (nothing to mount the fork over)"; exit 1; }
# FORK_SO comes from the container (host path); append only if missing and the file is writable (older builds)
if ! grep -q '^FORK_SO=' "$LCP/image_facts.env"; then
  if [ -w "$LCP/image_facts.env" ]; then echo "FORK_SO=$FORK" >> "$LCP/image_facts.env"
  else say "calib_build: image_facts.env has no FORK_SO and is not writable (root-owned); add FORK_SO=$FORK from a root container"; exit 1; fi
fi
[ "$(readlink -f "$(grep -m1 '^FORK_SO=' "$LCP/image_facts.env" | cut -d= -f2-)")" = "$FORK" ] || { say "calib_build: FORK_SO in image_facts.env != $FORK"; exit 1; }
verified || { say "calib_build: build finished but does not verify"; exit 1; }
say "calib_build: image facts: $(tr '\n' ' ' < "$LCP/image_facts.env")"
