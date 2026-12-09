#!/bin/bash
# dry_s3.sh <tag> <conc>: CPU dry run of s3_pd_2p1d4_8k.sh with docker/curl stubbed: prints every docker run (image, mounts,
# env, command) the chain would issue, using the PD_* env chain_env.sh exported. Writes only under $DRY_OUT.
S=$(cd "$(dirname "$0")/.." && pwd)
source "$S/s3_pd_lib8k.sh"
docker() { if [ "$1" = run ]; then printf 'DOCKER_RUN'; printf ' %q' "${@:2}"; echo; fi; return 0; }
curl() { echo '{"choices":[1]}'; return 0; }
pd_init() { TAG=$1; RUN=$DRY_OUT/$TAG; LBASE=$DRY_OUT/local/$TAG; M=/models-dummy; KIT=/kit-dummy; mkdir -p "$RUN" "$LBASE"
  say "init tag=$TAG img=$PD_IMG gem=$PD_GEM gemdir=$PD_GEM_DIR"; }
pd_wait_all() { if [ -n "${DRY_DIE:-}" ]; then say "yihou-dsv41-$TAG-p0 died during startup"; pd_stop; exit 4; fi; say "wait_all (dry)"; }
pd_point() { say "point $1 (dry) client_img=${PD_CLIENT_IMG:-default}"; }
pd_stop() { say "stop (dry)"; }
sleep() { :; }
source <(sed '1,/^source /d' "$S/${DRY_S3:-s3_pd_2p1d4_8g.sh}")
