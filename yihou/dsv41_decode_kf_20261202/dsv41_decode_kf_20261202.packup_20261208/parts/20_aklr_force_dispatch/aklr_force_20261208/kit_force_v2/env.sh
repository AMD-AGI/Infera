# AKLR test-node kit (DSv4.1-Flash decode ops on SGLang 0.5.23, crusoe MI355X). Sourced by every node-side script.
# Written 2026-12-04 for the dsv41 decode KF task (yihou/dsv41_decode_kf_20261202). English only.
# Rules: create/delete only under yihou dirs; no recursive delete; containers named yihou-dsv41-aklr-*; runtime dirs
# node-local (/mnt/m2m_nobackup/yihou), never NFS; no --pid host; kill by PID/PGID or docker stop of our own names.

# --- stack (AKLR main 61fb0fce4 stack.json, read 2026-12-04) ---
IMG=${IMG:-lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5}
STACK_AITER=${STACK_AITER:-a6c759b1fc700cbe856ebc57770c549ac010ea3b}
IX_SHA=8f29d8dc12329bb30a0300cd1c31f4e4cc2a19e4   # e2e.yaml client: SemiAnalysisAI/InferenceX

# --- paths ---
NFS=${FORCE_DRY_NFS:-/shared_nfs/yihou/aklr_node_20261204}  # (FORCE_DRY_NFS: dry runs only) kit snapshots, src bundles, results copies (small files only)
LOC=${LOC:-/mnt/m2m_nobackup/yihou/aklr_node}      # node-local: model, checkouts, caches, run dirs
MODEL_SRC=/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash
MODEL=$LOC/models/DeepSeek-V4.1-Flash
SERVED=deepseek-ai/DeepSeek-V4.1-Flash
OPS_ALL="mhc smla indexer moe gemm"
JOB=${SPUR_JOB_ID:-${JOB:-}}
HOST=$(hostname -s)
FNFS=$NFS/force_20261208b                          # force kit v2 (2026-12-08, 4 arms): kit_force_v2/, bundle, measured dirs, results/<host>
RES=${RES:-$LOC/results_force_20261208b}           # node-local results of this kit (v2) only; sync_results copies them to $FNFS/results/$HOST

ts() { date -u +%FT%TZ; }
stamp() { date -u +%Y%m%d-%H%M%S; }
say() { echo "[$(ts)] $*"; }

# Docker Hub pull, anonymous retry with an empty config dir under $LOC (crusoe stale-token case; nothing deleted).
pull_image() {
  docker image inspect "$1" > /dev/null 2>&1 && return 0
  timeout 2400 docker pull -q "$1" && return 0
  mkdir -p "$LOC/docker-anon"
  DOCKER_CONFIG="$LOC/docker-anon" timeout 2400 docker pull -q "$1"
}

# Latest staged AKLR bundle on NFS (stage_src.sh writes src/aklr_<stamp>.bundle and src/LATEST).
bundle_path() { echo "$NFS/src/$(cat "$NFS/src/LATEST")"; }

# Common docker flags (CI gpu_job.sh: kfd, dri, ipc host, seccomp unconfined, memlock) + spur label + host network.
docker_common() {  # docker_common <name> <gpus e.g. 0,1,2,3>
  DOCKER_ARGS=(--name "$1" --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576
    --shm-size 64g --label yihou.aklr=1 -e ROCR_VISIBLE_DEVICES="$2" -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/w/home)
  [ -n "$JOB" ] && DOCKER_ARGS+=(--label "spur_job_id=$JOB")
  return 0
}

sync_results() {  # copy node-local results (small files) to NFS; never deletes
  mkdir -p "$FNFS/results/$HOST"
  cp -rup "$RES/." "$FNFS/results/$HOST/" 2> /dev/null || true
}

# Checkouts are created inside containers (root-owned); host-side git must accept them without writing any config file
# (14:41Z A/B abort: "dubious ownership" -> "Could not access 'origin/main...HEAD'" -> no contract ids).
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
