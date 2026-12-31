#!/bin/bash
# ON the dev host (development host), ONE command once the pool has said "granted" for a the scheduler cluster MI355X job:
#   1 stage   kit + Hyperloom/AKLR checkouts + the kernel-forge skill scripts -> the scheduler cluster NFS $NK (rsync via the login node)
#   2 setup   ${NODE_EXEC}: node/setup_node.sh (image, node-local copies, venv + Forge + Claude CLI, preflight)
#   3 launch  ${NODE_EXEC}: node/launch_node.sh (detached containers: 5 campaigns on GPUs 0-4 with the anchor gate first -
#             MoE (3) and indexer (4) wait for the capture data, CHECKLIST 2b - re-measure on GPU 5, monitor); returns at once
#   4 burn    gpu-burn skill on GPUs 6,7 only (the scheduler cluster idle rule; user rule 12-02: at most the last two GPUs); with the
#             capture job #1 on GPUs 4-7 (KFCAP_RUN=1) a detached local waiter starts it after the capture is DONE
# Every step is short (< 10 min) except a first image pull inside step 2. Progress: kit/status.sh <job>.
# usage: launch_all.sh <allocation_id> [--dry-run] [--only stage|setup|launch|burn]
#   --dry-run: no ssh/scheduler; stages into a local mirror under kit/local_test/ and runs the node scripts' --dry-run.
# Env: see node/kit.env (MAX_HOURS, FORGE_MODEL, KB_OPTION, MODE, ...); LOGIN (scheduler login host). Deletes nothing.
set -uo pipefail
KIT=$(cd "$(dirname "$0")" && pwd)
FORGE=$(dirname "$KIT")
JOB=${1:?usage: launch_all.sh <allocation_id> [--dry-run] [--only step]}; shift
DRY=""; ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in --dry-run) DRY=1 ;; --only) ONLY=$2; shift ;; *) echo "unknown arg $1" >&2; exit 2 ;; esac
  shift
done
[[ "$JOB" =~ ^[0-9]+$ ]] || { echo "job must be numeric: $JOB" >&2; exit 2; }
# shellcheck source=node/kit.env
. "$KIT/node/kit.env"
LOGIN=${LOGIN:?set LOGIN to the scheduler login host}
RUN_REMOTE=${SCHEDULER_REMOTE:?set SCHEDULER_REMOTE to the scheduler adapter}
SKILL=${SKILL:?set SKILL to the kernel-forge skill directory}
BURN=${BURN:?set BURN to the optional historical stress launcher}
LOG=$KIT/local_test/launch_all_$(date -u +%Y%m%dT%H%M%SZ).log
mkdir -p "$KIT/local_test"
say() { echo "[launch_all $(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG"; }
want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }
ENVSTR="NODE_ROLE=$NODE_ROLE MAX_HOURS=$MAX_HOURS FORGE_MODEL='$FORGE_MODEL' KB_OPTION=$KB_OPTION MODE=${MODE:-auto} ANCHOR_POLICY=$ANCHOR_POLICY BEST_FROM=$BEST_FROM ANCHOR_RELAX_OPS='${ANCHOR_RELAX_OPS:-}' NS=${NS_R2:-$NS} $(env | grep -o '^BEST_UPTO_[A-Za-z0-9_]*=[0-9]*' | tr '\n' ' ')"
# round 2: BEST_FROM=<the scheduler cluster NFS pack dir> launch_all.sh <job>  -> every campaign starts from its round-1 best (node/kit.env)

if [ -n "$DRY" ]; then
  MIRROR=$KIT/local_test/nfs_mirror/maintainer_forge_kit
  DEST=$MIRROR
else
  DEST="$LOGIN:$NK"
fi

if want stage; then
  # kit version stamp: git HEAD of this worktree + sha256 over the staged kit files
  ( cd "$KIT" && { git rev-parse --short HEAD 2>/dev/null; date -u +%FT%TZ;
    find build node stage anchor tests -type f ! -path '*__pycache__*' -print0 | sort -z | xargs -0 sha256sum | sha256sum; } ) \
    > "$KIT/KIT_VERSION"
  say "stage -> $DEST ($(tr '\n' ' ' < "$KIT/KIT_VERSION"))"
  RS=(rsync -a --exclude __pycache__ --exclude local_test)
  if [ -n "$DRY" ]; then
    mkdir -p "$MIRROR"
  else
    ssh -o ConnectTimeout=15 "$LOGIN" "mkdir -p '$NK' '$NS'" || { say "ssh $LOGIN failed"; exit 3; }
  fi
  "${RS[@]}" "$KIT/" "$DEST/kit/" || exit 3
  "${RS[@]}" "$FORGE/src/aklr" "$FORGE/src/hyperloom" "$DEST/src/" || exit 3
  "${RS[@]}" "$SKILL/scripts" "$SKILL/assets" "$SKILL/references" "$SKILL/SKILL.md" "$DEST/skill/" || exit 3
  if [ "$KB_OPTION" = B ]; then
    FB=$KIT/local_test/preflight/sources
    [ -d "$FB/hyperloom-fa94e001b88d" ] && [ -d "$FB/aklr-fallback-5d59c935e7e4" ] || { say "KB_OPTION=B: fallback checkouts missing under $FB"; exit 3; }
    "${RS[@]}" "$FB/hyperloom-fa94e001b88d/" "$DEST/src_fallback/hyperloom/" || exit 3
    "${RS[@]}" "$FB/aklr-fallback-5d59c935e7e4/" "$DEST/src_fallback/aklr/" || exit 3
  fi
  say "stage done"
fi

if want setup; then
  if [ -n "$DRY" ]; then
    say "setup (dry): NK=$MIRROR bash $MIRROR/kit/node/setup_node.sh --dry-run"
    NK=$MIRROR FR=$KIT/local_test/node_fr_maintainer NS=$KIT/local_test/nfs_mirror/maintainer_status \
      bash "$MIRROR/kit/node/setup_node.sh" --dry-run 2>&1 | tee -a "$LOG" | tail -30
  else
    say "setup on job $JOB (first run: venv + Forge + Claude CLI, a few minutes; image pull adds 10-20 min if absent)"
    "$RUN_REMOTE" "${NODE_EXEC:?set the scheduler execution command} $JOB env $ENVSTR bash $NK/kit/node/setup_node.sh" 2>&1 | tee -a "$LOG" | tail -40
    rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] || { say "setup FAILED rc=$rc (log $LOG; node log $NS/setup.txt)"; exit 4; }
  fi
fi

if want launch; then
  if [ -n "$DRY" ]; then
    NK=$MIRROR FR=$KIT/local_test/node_fr_maintainer NS=$KIT/local_test/nfs_mirror/maintainer_status \
      bash "$MIRROR/kit/node/launch_node.sh" --dry-run 2>&1 | tee -a "$LOG"
  else
    "$RUN_REMOTE" "${NODE_EXEC:?set the scheduler execution command} $JOB env $ENVSTR bash $FR/kit/node/launch_node.sh" 2>&1 | tee -a "$LOG" | tail -20
    rc=${PIPESTATUS[0]}
    [ "$rc" = 0 ] || { say "launch FAILED rc=$rc"; exit 5; }
  fi
fi

if want burn; then
  DUR=$(( ${MAX_HOURS%.*} * 3600 + 7200 ))
  BENV=(GPU_STRESS_DIR="$NFS_ROOT/gpuburn" GPU_STRESS_SCRATCH_DIR="$FR/gpuburn_scratch" GPUBURN_IMAGE="$IMG")
  BCMD=(bash "$BURN" "${SCHEDULER_CLUSTER:?set SCHEDULER_CLUSTER}:$JOB" start "$BURN_GPUS" --load gemm_bf16 --duration "$DUR" --sample-interval 10
        --purpose "Synthetic GPU hardware stress experiment: sustained BF16 GEMM busy %, power, temperature on GPUs $BURN_GPUS while GPUs 0-5 run decode-kernel optimisation (dsv41 KF)")
  if [ "$KFCAP_RUN" = 1 ] && [ -n "${BURN_STOP_AT_DONE:-}" ] && [ -z "${BURN_NOW:-}" ]; then
    # capture on other GPUs: burn now; a detached local waiter stops GPU $BURN_STOP_AT_DONE's burn at kfcap DONE
    # (that GPU then belongs to the re-measure)
    if [ -n "$DRY" ]; then
      echo "DRY: env ${BENV[*]} ${BCMD[*]}; setsid nohup bash $KIT/burn_after_kfcap.sh $JOB stop" | tee -a "$LOG"
    else
      env "${BENV[@]}" "${BCMD[@]}" 2>&1 | tee -a "$LOG" | tail -4
      setsid nohup env NODE_ROLE="$NODE_ROLE" bash "$KIT/burn_after_kfcap.sh" "$JOB" stop > "$KIT/local_test/burn_waiter_$JOB.log" 2>&1 < /dev/null &
      say "burn on $BURN_GPUS; waiter pid $! stops GPU $BURN_STOP_AT_DONE at kfcap DONE"
    fi
  elif [ "$KFCAP_RUN" = 1 ] && [ -z "${BURN_NOW:-}" ]; then
    # GPUs 6,7 belong to the capture job #1 first: a detached local waiter starts the burn after it
    if [ -n "$DRY" ]; then
      echo "DRY: setsid nohup bash $KIT/burn_after_kfcap.sh $JOB (then: env ${BENV[*]} ${BCMD[*]})" | tee -a "$LOG"
    else
      setsid nohup env NODE_ROLE="$NODE_ROLE" bash "$KIT/burn_after_kfcap.sh" "$JOB" > "$KIT/local_test/burn_waiter_$JOB.log" 2>&1 < /dev/null &
      say "burn waiter pid $! (log local_test/burn_waiter_$JOB.log): burn starts when kfcap is DONE"
    fi
  elif [ -n "$DRY" ]; then
    echo "DRY: env ${BENV[*]} ${BCMD[*]}" | tee -a "$LOG"
  else
    say "gpu-burn on GPUs $BURN_GPUS for ${DUR}s"
    env "${BENV[@]}" "${BCMD[@]}" 2>&1 | tee -a "$LOG" | tail -10
  fi
fi
say "done. status: bash $KIT/status.sh $JOB   (reads $NS/STATUS.md; first anchor lines ~5-10 min after launch)"
