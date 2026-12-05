#!/bin/bash
# Dry run (CPU, no docker) of aklr-node's chain_env.sh for ARM=overlay with OVL_DIR=ovl_0523 (forge2 12-05): prints the D
# docker run and checks the overlay mounts/env reach D only. Writes only under forge/port0523/dry_<stamp>. Deletes nothing.
K=/var/tmp/yihou/aklr_node/kit/pd; P=$(cd "$(dirname "$0")" && pwd); source "$K/../env.sh"
OUT=$P/dry_$(date -u +%Y%m%dT%H%M%S); mkdir -p "$OUT"; fail=0
check() { if grep -q -- "$2" "$1"; then echo "  ok   $3"; else echo "  FAIL $3 (no '$2')"; fail=1; fi; }
nocheck() { if grep -q -- "$2" "$1"; then echo "  FAIL $3 (found '$2')"; fail=1; else echo "  ok   $3"; fi; }
ARM=overlay; log=$OUT/$ARM.log
( OP=all; DIS=0; SRC=$OUT/src; A=$OUT/a; R=$OUT/r; T=s16-dryov; CONC=320; JOB=1; LOC=/var/tmp/yihou/forge2_flydsl042/dry_loc_$(date -u +%H%M%S); OVL_DIR=${OVL:?OVL}
  KS=$K; LT=$OUT/lt; D=/sgl-workspace/sglang/python/sglang/srt; NIGHTLY=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
  CI=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; RES=$OUT/res; mkdir -p "$R" "$LOC"
  CHAIN_DRY_BUILD=1; DRY_OUT=$OUT; export DRY_OUT; CHAIN_RUNNER="bash $K/dry/dry_s3.sh"; source "$K/chain_env.sh"; cat "$OUT/$T/s3.log"; cat "$R/aklr_arm.txt" ) > "$log" 2>&1
for r in p0 p1 d0; do grep "^DOCKER_RUN.*-$r " "$log" > "$OUT/$r"; done
echo "docker runs: $(grep -c '^DOCKER_RUN' "$log")"
check "$OUT/d0" ":/kfov6:ro" "D mounts the overlay"
check "$OUT/d0" ":/kfov5_topk:ro" "D mounts the topk .so dir"
check "$OUT/d0" "zz_kfov6_0523.pth:ro" "D mounts the .pth"
check "$OUT/d0" ":/kfov6_flydsl:ro" "D mounts flydsl 0.4.2"; check "$OUT/d0" "KFOV_FLYDSL_EXPECT=0.4.2" "D env flydsl expect"; grep -o "KFOV_OPS=[^ ]*" "$OUT/d0" | head -1
check "$OUT/d0" "KFOV_COMPAT=0523" "D env KFOV_COMPAT"
nocheck "$OUT/d0" "AKLR_" "D has no AKLR env"; nocheck "$OUT/d0" "install_aklr" "D has no AKLR install"
for r in p0 p1; do nocheck "$OUT/$r" "kfov" "$r has no overlay"; done
grep "^overlay_" "$log"; echo "fail=$fail out=$OUT"
