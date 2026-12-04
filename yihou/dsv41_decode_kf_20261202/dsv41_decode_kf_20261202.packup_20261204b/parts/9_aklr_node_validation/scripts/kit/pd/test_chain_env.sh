#!/bin/bash
# test_chain_env.sh: CPU check of chain_env.sh + lib8k for arms off/on/native (no docker, no node). Exit 1 on any failure.
K=$(cd "$(dirname "$0")" && pwd); source "$K/../env.sh"
OUT=/var/tmp/yihou/aklr_node/dry_out/$(stamp); mkdir -p "$OUT"; fail=0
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
[ $fail = 0 ] && echo "ALL OK" || { echo "FAILURES"; exit 1; }
