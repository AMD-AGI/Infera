#!/bin/bash
# launch_arm.sh <node> <node_tag(<=8)> <arm> [conc=768] [go script, default go_rt.sh] -- run from a16-19; detaches on the node.
# Arms (one variable per run against the arm noted):
#   e1bsgl : old sglang gateway (image's sgl-model-gateway), cache_aware + --max-tree-size 1073741824, power_of_two least_requests
#            (= E1b 339,481.3, 2026-12-02 n06-33) on the derived image.
#   inf1   : Infera 0.3.4 router: kv-aware 20/2, session affinity prefill, guard release completion, decode input demand on,
#            decode request weight 1e6 (~least_requests over D ranks), --router-tokenize on, token prefix cache default (2048 MB).
set -euo pipefail
NODE=${1:?node}; NT=${2:?node_tag}; ARM=${3:?arm}; CONC=${4:-768}; GO=${5:-go_rt.sh}; PTS=${POINTS:-$CONC}
S=/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_router_infera_20261210/scripts
INF_BASE="--router-policy kv-aware --kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2 --session-affinity prefill --pd-prefill-guard-release completion --decode-input-demand on --decode-request-weight 1000000"
case "$ARM" in
  e1bsgl) ENV="ROUTER=sgl PPOL=cache_aware DPOL=power_of_two PD_RT_EXTRA='--max-tree-size 1073741824'" ;;
  inf1|inf1b|inf1c) ENV="ROUTER=infera RTENV= INF_RT_ARGS='$INF_BASE --router-tokenize on'" ;;
  *) echo "unknown arm $ARM" >&2; exit 2 ;;
esac
timeout 30 ssh -n -o BatchMode=yes "$NODE" "cd /tmp && $ENV POINTS='$PTS' setsid nohup bash $S/$GO $NT $ARM $CONC > /dev/null 2>&1 < /dev/null & sleep 2; echo launched $NT $ARM \$(date -u +%T)"
