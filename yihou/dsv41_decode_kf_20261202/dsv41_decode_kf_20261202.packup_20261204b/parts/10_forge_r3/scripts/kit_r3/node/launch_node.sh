#!/bin/bash
# ON the crusoe node (host side, via `spur exec <job> bash $FR/kit/node/launch_node.sh`, uid yihou): start the detached
# role containers and return at once (containers outlive spur exec; each role chains its own steps):
#   GPU 0-4    campaign <op> (GEMM, sparse MLA, mHC, MoE, indexer): [MoE/indexer: wait for the capture data] -> anchor
#              (incumbent vs in-model, fail fast) -> seal gate -> wait all anchors (non-data ops) -> engine checkout ->
#              stagger on the previous op's baseline_measured -> Forge (fresh, or resume with MODE=resume)
#   GPU 4-7    kfcap (first): real-text capture for MoE/indexer (node/ctr_kfcap.sh), then GPU 4 = indexer campaign
#   GPU 5      remeasure: every new engine commit re-measured with the sealed workset (base/cand/base)
#   no GPU     monitor: $NS/STATUS.md every 5 min
# gpu-burn on GPUs 6,7 is started from the dev host by launch_all.sh (gpu-burn skill). Deletes nothing.
# usage: launch_node.sh [--dry-run]     env: MODE=auto|fresh|resume (default auto), MAX_HOURS, FORGE_MODEL, ...
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=kit.env
. "$HERE/kit.env"
DRY=""; [ "${1:-}" = "--dry-run" ] && DRY=1
say() { echo "[launch $(date -u +%H:%M:%SZ)] $*"; }
for p in "$FR" "$NS"; do case "$p" in *yihou*) ;; *) echo "path without yihou: $p" >&2; exit 2;; esac; done
if [ -z "$DRY" ]; then
  [ -f "$FR/state/forge_sources.json" ] || { echo "setup not done on this node ($FR/state/forge_sources.json missing): run setup_node.sh" >&2; exit 2; }
  [ "$(stat -c %a "$ENVF")" = 600 ] || { echo "gateway env file must exist with mode 0600: $ENVF" >&2; exit 4; }
  mkdir -p "$FR/runs" "$NS" "$(dirname "$MODEL")"
fi
RG=$(getent group render 2>/dev/null | cut -d: -f3)
BASE=(docker run -d --rm --network host --ipc host $([ "$CTR_USER" = root ] || echo --user "$(id -u):$(id -g)") -e IS_SANDBOX=1 --group-add video ${RG:+--group-add "$RG"}
      --cap-add SYS_PTRACE -e FR="$FR" -e NS="$NS" -e OPS="$OPS" -e MAX_HOURS="$MAX_HOURS" -e FORGE_MODEL="$FORGE_MODEL"
      -e ANCHOR_TOL="$ANCHOR_TOL" -e ANCHOR_POLICY="$ANCHOR_POLICY" -e STAGGER_MAX_S="$STAGGER_MAX_S"
      -e KB_OPTION="$KB_OPTION" -e KB_REL="$KB_REL" -e MODE="${MODE:-auto}" -e DATA_OPS="$DATA_OPS" -e KFCAP="$KFCAP"
      -e DATA_WAIT_MAX_S="$DATA_WAIT_MAX_S" -e KFCAP_RUN="$KFCAP_RUN" -v "$FR:$FR" -v "$NS:$NS"
      -e BEST_FROM="$BEST_FROM" -e ANCHOR_RELAX_OPS="${ANCHOR_RELAX_OPS:-}" -e ANCHOR_RELAX_TOL="${ANCHOR_RELAX_TOL:-0.25}" -e ROUND="${ROUND:-2}" $(env | grep -o "^BEST_UPTO_[A-Za-z0-9_]*=[0-9]*" | sed "s/^/-e /")
      ${BEST_FROM:+-v "$BEST_FROM:$BEST_FROM:ro"} ${REFS_DIR:+-v "$REFS_DIR:$REFS_DIR:ro"} -e REFS_DIR="${REFS_DIR:-}")
GPUDEV=(--device /dev/kfd --device /dev/dri)

start() {   # start NAME GPU ARGS...
  local name=$1 gpu=$2; shift 2
  local extra=()
  # HIP_VISIBLE_DEVICES only (with ROCR_VISIBLE_DEVICES too, HIP indexes the ROCR subset and index g>0 breaks)
  [ "$gpu" = none ] || extra=(-e HIP_VISIBLE_DEVICES="$gpu")
  if [ -n "$DRY" ]; then
    echo "DRY: ${BASE[*]} ${GPUDEV[*]} --name $name ${extra[*]} $* "
    return 0
  fi
  if docker inspect "$name" >/dev/null 2>&1; then say "$name already running (left alone)"; return 0; fi
  "${BASE[@]}" "${GPUDEV[@]}" --name "$name" "${extra[@]}" "$@" >/dev/null && say "started $name (GPU $gpu)"
}

i=0; prev=""
read -r -a G <<<"$CAMPAIGN_GPUS"
for op in $OPS; do
  g=${G[$i]:?not enough CAMPAIGN_GPUS for OPS}
  short=${op#dsv41_}; short=${short%_decode}
  start "$CTR_PREFIX-c-$short" "$g" --env-file "$ENVF" --entrypoint bash "$IMG" "$FR/kit/node/ctr_role.sh" campaign "$op" $prev
  prev=$op; i=$((i + 1))
done
# capture job #1 on GPUs 4-7 (MoE routing + indexer chains); the MoE/indexer campaigns wait for its DONE
if [ "$KFCAP_RUN" = 1 ]; then
  if [ -z "$DRY" ] && [ -f "$KFCAP/DONE" ]; then
    say "kfcap DONE already present: not started"
  else
    start "$CTR_PREFIX-kfcap" "$KFCAP_GPUS" --env-file "$FR/kit/capture/dsv41_nt_d.env" -e HF_HUB_OFFLINE=1 \
      -e HF_HOME="$KFCAP_HF_HOME" -e MODEL="$MODEL" -e MODEL_SRC="$MODEL_SRC" -e MODEL_SRC_ALT="$MODEL_SRC_ALT" -e KFCAP_HF_HOME="$KFCAP_HF_HOME" \
      -e KFCAP_WAVES="${KFCAP_WAVES:-}" -v "$(dirname "$MODEL"):$(dirname "$MODEL")" -v /shared_nfs:/shared_nfs \
      -v "$ENGRAM_OVERLAY:$ENGRAM_TARGET:ro" --entrypoint bash "$IMG" "$FR/kit/node/ctr_kfcap.sh"
  fi
fi
[ -z "${OPS// }" ] || start "$CTR_PREFIX-remeasure" "$REMEASURE_GPU" --entrypoint bash "$IMG" "$FR/kit/node/ctr_role.sh" remeasure
start "$CTR_PREFIX-monitor" none --entrypoint bash "$IMG" "$FR/kit/node/ctr_role.sh" monitor
# continuous NFS sync of every KEEP (user rule 12-03): $NS/live/<op>/ every 60 s on a new HEAD, full every 10 min
[ -z "${OPS// }" ] || start "$CTR_PREFIX-sync" none --entrypoint bash "$IMG" "$FR/kit/node/ctr_sync.sh"
[ -n "$DRY" ] || docker ps --filter "name=$CTR_PREFIX" --format '{{.Names}} {{.Status}}'
say "progress: $NS/STATUS.md (5 min), $NS/<op>/phase.txt, $NS/<op>/anchor.json, $NS/remeasure/REMEASURE.log"
