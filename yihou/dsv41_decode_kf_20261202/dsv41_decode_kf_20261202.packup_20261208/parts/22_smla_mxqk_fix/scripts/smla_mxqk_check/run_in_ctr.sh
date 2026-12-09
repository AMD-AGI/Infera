#!/usr/bin/env bash
# Runs INSIDE the container yihou-dsv41-mxqk (started by launch_oai.sh). Four lanes, one GPU each (container indices
# from LANE_GPUS, default 0,1,2,3), all in parallel:
#   lane 0  M1-validate MX on : aklr validate --validators audit,bench on the PR #512 tree (061ebd0e3), its 2 dsv4 schemas
#   lane 1  M1-validate MX off: the same on the F1 tree (_MX_QK_ROWS emptied; schemas 8d623d38 / c950eccb)
#   lane 2  mxqk_check.py --schemas inv_rope (M1 direct, M2 kexp127, M3 Q chunks, per-op timing MX on vs off)
#   lane 3  mxqk_check.py --schemas plain
# Layout: /kit (ro), /w/pr and /w/f1 (rw AKLR trees; validate writes measurements back into their schemas), /out (rw),
# /cache (rw). Markers: /out/DONE (all lanes finished; per-lane rc in /out/lanes.rc) or /out/STOP (a precheck failed).
# Env: LANE_GPUS, TRIALS (default 3), DEADLINE_MIN (per lane, default 60). Deletes nothing.
set -uo pipefail
LANE_GPUS=${LANE_GPUS:-0,1,2,3}; TRIALS=${TRIALS:-3}; DEADLINE_MIN=${DEADLINE_MIN:-60}
mkdir -p /out/lanes /cache/triton /cache/xdg /cache/flydsl-runtime /cache/flydsl-autotune /cache/aklr-kernels /cache/tmp
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 TMPDIR=/cache/tmp \
  TRITON_CACHE_DIR=/cache/triton XDG_CACHE_HOME=/cache/xdg FLYDSL_RUNTIME_CACHE_DIR=/cache/flydsl-runtime \
  FLYDSL_AUTOTUNE_CACHE_DIR=/cache/flydsl-autotune AKLR_KERNEL_CACHE_DIR=/cache/aklr-kernels \
  AKLR_SGLANG_PLUGIN=0 AKLR_VLLM_PLUGIN=0 AKLR_AITER_PLUGIN=0 AKLR_TRACE=0
say() { echo "$(date -u +%FT%TZ) [mxqk ctr] $*" | tee -a /out/ctr.log; }
stop() { say "STOP: $*"; echo "$*" > /out/STOP; exit 1; }

say "start LANE_GPUS=$LANE_GPUS TRIALS=$TRIALS DEADLINE_MIN=$DEADLINE_MIN"
python3 - <<'PY' 2>&1 | tee -a /out/env.txt
import importlib.metadata as md, torch, triton, sys
print("python", sys.version.split()[0], "torch", torch.__version__, "hip", torch.version.hip, "triton", triton.__version__)
for d in ("amd-aiter", "sglang", "pydantic"):
    try:
        print(d, md.version(d))
    except Exception as e:
        print(d, "missing", e)
print("gpus", torch.cuda.device_count(), [torch.cuda.get_device_properties(i).gcnArchName for i in range(torch.cuda.device_count())])
PY
(cd /kit && sha256sum -c --quiet SOURCES.sha256) || stop "kit hash"
python3 -I /kit/mxqk_check.py --aklr-src /w/pr --dry-run > /out/dryrun_in_ctr.log 2>&1 || stop "in-container dry run (see /out/dryrun_in_ctr.log)"
say "in-container dry run OK"
SCH=aklr/plugins/sglang/layers/sparse_mla/impls/triton
IFS=, read -r -a G <<< "$LANE_GPUS"
[ "${#G[@]}" -ge 4 ] || stop "need 4 GPUs in LANE_GPUS"
lane() {   # name gpu cmd...
  local name=$1 g=$2; shift 2
  say "lane $name gpu $g start"
  HIP_VISIBLE_DEVICES=$g timeout "$((DEADLINE_MIN * 60))" "$@" > "/out/lanes/$name.log" 2>&1
  local rc=$?
  echo "$name $rc" >> /out/lanes.rc
  say "lane $name gpu $g rc=$rc"
}
validate() {   # tree out   (aklr validate needs a git repo; the trees come from tar archives)
  cd "$1" || return 1
  git rev-parse --show-toplevel > /dev/null 2>&1 || { git init -q && git -c user.name=yihou -c user.email=yihou@amd.com \
    add -A && git -c user.name=yihou -c user.email=yihou@amd.com commit -q -m "tree $1"; } || return 1
  PYTHONPATH=$1 python3 -m aklr validate --validators audit,bench --devices 0 --out "$2" \
    $SCH/dsv4_sparse_decode_*/*.json
}
lane validate_mx_on  "${G[0]}" bash -c "$(declare -f validate); SCH=$SCH; validate /w/pr /out/validate_mx_on" &
lane validate_mx_off "${G[1]}" bash -c "$(declare -f validate); SCH=$SCH; validate /w/f1 /out/validate_mx_off" &
lane mxqk_inv_rope "${G[2]}" python3 -I /kit/mxqk_check.py --aklr-src /w/pr --schemas inv_rope --trials "$TRIALS" \
  --out /out/mxqk_inv_rope.jsonl &
lane mxqk_plain "${G[3]}" python3 -I /kit/mxqk_check.py --aklr-src /w/pr --schemas plain --trials "$TRIALS" \
  --out /out/mxqk_plain.jsonl &
wait
python3 -I /kit/summarize.py /out > /out/SUMMARY.md 2> /out/summarize.err || say "summarize failed (see /out/summarize.err)"
say "done; /out/SUMMARY.md"
cp /out/lanes.rc /out/DONE
