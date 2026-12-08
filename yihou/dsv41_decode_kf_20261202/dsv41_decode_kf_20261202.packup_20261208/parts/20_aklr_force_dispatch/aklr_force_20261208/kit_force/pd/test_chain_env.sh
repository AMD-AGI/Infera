#!/bin/bash
# test_chain_env.sh: CPU check of chain_env.sh + lib8k for arms off/on/native (no docker, no node). Exit 1 on any failure.
K=$(cd "$(dirname "$0")" && pwd); source "$K/../env.sh"
OUT=/var/tmp/yihou/aklr_force_20261208/dry_out/chain_env_$(stamp); mkdir -p "$OUT"; fail=0
check() { if grep -q -- "$2" "$1"; then echo "  ok   $3"; else echo "  FAIL $3 (no '$2')"; fail=1; fi; }
nocheck() { if grep -q -- "$2" "$1"; then echo "  FAIL $3 (found '$2')"; fail=1; else echo "  ok   $3"; fi; }
for ARM in off on native; do
  log=$OUT/$ARM.log; : > "$log"
  ( OP=all; DIS=$([ $ARM = off ] && echo a@1.0,b@1.0 || echo 0); SRC=$OUT/src.$ARM; A=$OUT/a.$ARM; R=$OUT/r.$ARM; T=s16-dry$ARM; CONC=320; JOB=1
    KS=$K; LT=$OUT/lt; D=/sgl-workspace/sglang/python/sglang/srt; NIGHTLY=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
    CI=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; RES=$OUT/res; mkdir -p "$R" "$RES/validate/src.$ARM/validation-report/schemas"
    DRY_OUT=$OUT; export DRY_OUT; CHAIN_RUNNER="bash $K/dry/dry_s3.sh"; source "$K/chain_env.sh"; cat "$OUT/s16-dry$ARM/s3.log" ) > "$log" 2>&1
  echo "== arm $ARM"
  n=$(grep -c '^DOCKER_RUN' "$log"); [ "$n" = 4 ] && echo "  ok   4 docker runs (p0 p1 d0 rt)" || { echo "  FAIL docker runs $n"; fail=1; }
  for r in p0 p1 d0; do grep "^DOCKER_RUN.*-$r " "$log" > "$OUT/$ARM.$r"; done; grep '^DOCKER_RUN.*-rt ' "$log" > "$OUT/$ARM.rt"
  for r in p0 p1 d0; do
    check "$OUT/$ARM.$r" "$IMG" "$r image = AKLR image"
    check "$OUT/$ARM.$r" "fastokens==0.3.7" "$r installs fastokens"
    check "$OUT/$ARM.$r" "--tokenizer-backend\\\\ fastokens" "$r keeps --tokenizer-backend fastokens"
    check "$OUT/$ARM.$r" "disaggregation/mooncake/conn.py:ro" "$r GEM conn.py overlay"
    check "$OUT/$ARM.$r" "layers/engram.py:ro" "$r engram overlay"
    check "$OUT/$ARM.$r" "--attn-dp-size" "$r attn-dp-size"
  done
  check "$OUT/$ARM.rt" "v1.0.0-rocm10-mi35x-20261201" "router image = nightly"
  check "$OUT/$ARM.rt" "sgl-router" "router = sgl-router"
  check "$OUT/$ARM.rt" "--policy\\\\ sticky" "router sticky"
  check "$log" "client_img=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111" "client image (11-11)"
  check "$OUT/$ARM.p0" "kv-events-config" "P kv-events"
  nocheck "$OUT/$ARM.d0" "kv-events-config" "D no kv-events"
  nocheck "$OUT/$ARM.p0" "install_aklr" "P has no AKLR"
  nocheck "$OUT/$ARM.p0" "AKLR_" "P has no AKLR env"
  if [ $ARM = native ]; then nocheck "$OUT/$ARM.d0" "install_aklr" "D no AKLR (native)"; nocheck "$OUT/$ARM.d0" "AKLR_" "D no AKLR env (native)"
  else
    check "$OUT/$ARM.d0" "install_aklr.sh" "D installs AKLR"; check "$OUT/$ARM.d0" ":/aklr " "D AKLR checkout rw"
    check "$OUT/$ARM.d0" "AKLR_MEASURED_DIR=/aklr_measured" "D measured dir env"; check "$OUT/$ARM.d0" ":/aklr_measured:ro" "D measured dir mount"
    check "$OUT/$ARM.d0" "AKLR_TRACE=all" "D trace"; check "$OUT/$ARM.d0" "AKLR_DISABLE=$([ $ARM = off ] && echo "a@1.0\\\\,b@1.0" || echo 0)" "D AKLR_DISABLE"
    nocheck "$OUT/$ARM.d0" "SGLANG_PLUGINS" "D keeps image plugins"
  fi
done
# EXPORT=1 + PROBE_SMLA=1 on arm on (probe needs the checkout's route file to equal the probe's base)
ARM=on; log=$OUT/onx.log
( OP=all; DIS=0; SRC=$OUT/src.onx; A=$OUT/a.onx; R=$OUT/r.onx; T=s16-dryonx; CONC=320; JOB=1; KS=$K; LT=$OUT/lt
  D=/sgl-workspace/sglang/python/sglang/srt; NIGHTLY=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
  CI=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; RES=$OUT/res; LOC=$OUT/loc
  mkdir -p "$R" "$RES/validate/src.onx/validation-report/schemas" "$A/aklr/plugins/sglang/layers/sparse_mla"
  cp "$K/probe/base_dsv4_decode_route.py" "$A/aklr/plugins/sglang/layers/sparse_mla/dsv4_decode_route.py"
  EXPORT=1 PROBE_SMLA=1; DRY_OUT=$OUT; export DRY_OUT; CHAIN_RUNNER="bash $K/dry/dry_s3.sh"; source "$K/chain_env.sh"
  cat "$OUT/s16-dryonx/s3.log"; cat "$R/aklr_arm.txt" ) > "$log" 2>&1
echo "== arm on + EXPORT + PROBE_SMLA"
grep '^DOCKER_RUN.*-d0 ' "$log" > "$OUT/onx.d0"
check "$OUT/onx.d0" "AKLR_EXPORT=1" "D AKLR_EXPORT=1"
check "$OUT/onx.d0" ":/aklr_export " "D export dir mounted rw"
check "$OUT/onx.d0" "dsv4_decode_route_probe.py:/aklr/aklr/plugins/sglang/layers/sparse_mla/dsv4_decode_route.py:ro" "D smla probe mounted"
check "$log" "probe_smla=on" "probe enabled (base sha matched)"
grep '^DOCKER_RUN.*-p0 ' "$log" > "$OUT/onx.p0"; nocheck "$OUT/onx.p0" "probe" "P has no probe"; nocheck "$OUT/onx.p0" "AKLR_EXPORT" "P has no export"
# arm overlay: fake OVL_DIR (mounts.txt + env.txt), D-only ro mounts + env, no AKLR anywhere
OV=$OUT/ovl; mkdir -p "$OV/ab_overlay6" "$OV/topk"; : > "$OV/zz_kfov6.pth"
printf '%s\n' "# test" "ab_overlay6:/kfov5" "topk:/kfov5_topk" "zz_kfov6.pth:/usr/local/lib/python3.12/dist-packages/zz_kfov6.pth" > "$OV/mounts.txt"
printf '%s\n' "KFOV_OPS=moe,indexer" "KFOV_REPORT=/yihou/run/kfov" > "$OV/env.txt"
log=$OUT/ovl.log
( ARM=overlay; OP=all; DIS=none; SRC=; A=; R=$OUT/r.ovl; T=s16-dryovl; CONC=320; JOB=1; KS=$K; LT=$OUT/lt
  D=/sgl-workspace/sglang/python/sglang/srt; NIGHTLY=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201
  CI=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; RES=$OUT/res; LOC=$OUT/loc; mkdir -p "$R"
  OVL_DIR=$OV; CHAIN_DRY_BUILD=1; DRY_OUT=$OUT; export DRY_OUT; CHAIN_RUNNER="bash $K/dry/dry_s3.sh"; source "$K/chain_env.sh"
  cat "$OUT/s16-dryovl/s3.log"; cat "$R/aklr_arm.txt" ) > "$log" 2>&1
echo "== arm overlay"
grep '^DOCKER_RUN.*-d0 ' "$log" > "$OUT/ovl.d0"; grep '^DOCKER_RUN.*-p0 ' "$log" > "$OUT/ovl.p0"
check "$OUT/ovl.d0" "$IMG" "D image = AKLR image"
check "$OUT/ovl.d0" "loc/overlay/s16-dryovl/ab_overlay6:/kfov5:ro" "D overlay dir mount (node-local copy)"
check "$OUT/ovl.d0" "topk:/kfov5_topk:ro" "D topk mount"
check "$OUT/ovl.d0" "zz_kfov6.pth:/usr/local/lib/python3.12/dist-packages/zz_kfov6.pth:ro" "D pth mount"
check "$OUT/ovl.d0" "KFOV_REPORT=/yihou/run/kfov" "D overlay env"
nocheck "$OUT/ovl.d0" "install_aklr" "D no AKLR install"; nocheck "$OUT/ovl.d0" "AKLR_" "D no AKLR env"
nocheck "$OUT/ovl.p0" "kfov" "P no overlay"
check "$OUT/ovl.d0" "fastokens==0.3.7" "D fastokens"
[ $fail = 0 ] && echo "ALL OK" || { echo "FAILURES"; exit 1; }
