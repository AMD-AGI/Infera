#!/usr/bin/env bash
# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
# Create the owned container for the TP8/EP8/DPA decode point on this bare-metal host.
# Adapted from an earlier experiment pack-up's create_container script:
# the cluster allocation guards and node-name guards are removed (bare-metal host, no scheduler);
# the Infera guide also binds the output location and isolates AITER tables by image.
set -euo pipefail

TOOL_ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
REPO=$(cd "$TOOL_ROOT/.." && pwd -P)   # bind-mounted into the container
source "$TOOL_ROOT/scripts/output_workspace.sh"

CONTAINER=${CONTAINER:-kb-glm52-decode}
[[ "$CONTAINER" =~ ^kb-[A-Za-z0-9_-]+$ ]] || { printf 'Container name must start with kb-: %s\n' "$CONTAINER" >&2; exit 2; }

# Pinned by digest. On the bare-metal host the cluster image archive was absent; the digest used
# there was a local image probed to carry the same SGLang / AITER / torch as the pack-up.
IMAGE=${IMAGE:?set IMAGE to the pinned image digest (sha256:...)}
IMAGE_ID=$(tool3_image_id "$IMAGE") || {
    printf 'Pinned image not present: %s\n' "$IMAGE" >&2
    exit 1
}
IMAGE_KEY=${IMAGE_ID#sha256:}

MODEL=${MODEL:-${MODEL_DIR:?set MODEL_DIR}}
GPU_DEVICES=${GPU_DEVICES:-0,1,2,3,4,5,6,7}
[[ "$GPU_DEVICES" =~ ^[0-7](,[0-7])*$ ]] || exit 2

# AITER writes lock files next to its tuned-GEMM CSVs in /tmp/aiter_configs, which is root-owned in
# the image; as a non-root user that fails. Bind a host-owned copy of the image's own CSVs over it so
# the tuned configs (which affect kernel selection) are preserved byte-for-byte and writable.
if [[ -n "${AITER_CONFIGS:-}" ]]; then
    [[ -f "$AITER_CONFIGS/bf16_tuned_gemm.csv" ]] || {
        printf 'AITER_CONFIGS must point to an existing prepared table directory: %s\n' "$AITER_CONFIGS" >&2
        exit 2
    }
else
    AITER_CONFIGS="${HOST_SCRATCH:?set HOST_SCRATCH}/glm52-aiter-configs/$IMAGE_KEY"
    mkdir -p -- "$AITER_CONFIGS"
    (
        flock -x 9
        stamp="$AITER_CONFIGS/.infera-ready-image"
        if [[ -f "$stamp" && -f "$AITER_CONFIGS/bf16_tuned_gemm.csv" ]] &&
            [[ "$(<"$stamp")" == "$IMAGE_ID" ]]; then
            exit 0
        fi
        # Extract as the invoking user so a root-squashed scratch mount remains writable.
        docker run --rm --user 0:0 --entrypoint tar "$IMAGE_ID" -C /tmp/aiter_configs -cf - . |
            tar -C "$AITER_CONFIGS" --no-same-owner --no-overwrite-dir -xf -
        test -f "$AITER_CONFIGS/bf16_tuned_gemm.csv"
        printf '%s\n' "$IMAGE_ID" > "$stamp"
    ) 9>"$AITER_CONFIGS/.infera-prepare-lock"
fi

# The host resolves this uid through LDAP/sssd, so it is absent from /etc/passwd and from the image.
# torch's inductor calls getpass.getuser() -> pwd.getpwuid() at import time and dies with
# `KeyError: getpwuid(): uid not found`. Synthesize a passwd/group file carrying our entry.
NSS_DIR=${NSS_DIR:-${HOST_SCRATCH:?set HOST_SCRATCH}/glm52-nss}
mkdir -p "$NSS_DIR"
{ cat /etc/passwd; getent passwd "$(id -u)"; } > "$NSS_DIR/passwd"
{ cat /etc/group; getent group "$(id -g)"; getent group video; getent group render; } > "$NSS_DIR/group"

[[ -d "$MODEL" ]] || { printf 'Model path missing: %s\n' "$MODEL" >&2; exit 1; }
if docker container inspect "$CONTAINER" >/dev/null 2>&1; then
    printf 'Refusing to clobber existing container: %s\n' "$CONTAINER" >&2; exit 1
fi

OUTPUT_MOUNT=$(tool3_output_root)
MODEL_ROOT=$(realpath -- "$MODEL")
if [[ "$OUTPUT_MOUNT" == / || "$OUTPUT_MOUNT" == "$MODEL_ROOT" || "$OUTPUT_MOUNT" == "$MODEL_ROOT/"* ]]; then
    printf 'Set WS or OUTPUT_ROOT to a separate output directory: %s\n' "$OUTPUT_MOUNT" >&2
    exit 2
fi
mkdir -p -- "$OUTPUT_MOUNT"
OUTPUT_BIND=()
if [[ "$OUTPUT_MOUNT" != "$REPO" && "$OUTPUT_MOUNT" != "$REPO/"* ]]; then
    OUTPUT_BIND=(-v "$OUTPUT_MOUNT:$OUTPUT_MOUNT")
fi

# The repo lives on an NFS home export with root_squash: a container running as root cannot write
# result files into the workspace (verified — `touch` returns EPERM). Run as the host user instead,
# with the video/render groups the ROCm devices need.
docker run -d --name "$CONTAINER" --label owner="$USER" --label task=glm52-internal-decode \
    -w / --network host --ipc=host --shm-size 32g \
    --user "$(id -u):$(id -g)" --group-add video --group-add render \
    --device=/dev/kfd --device=/dev/dri \
    --security-opt seccomp=unconfined --ulimit memlock=-1:-1 \
    -v "$REPO:$REPO" -v "$MODEL:$MODEL:ro" "${OUTPUT_BIND[@]}" \
    -v "$AITER_CONFIGS:/tmp/aiter_configs" \
    -v "$NSS_DIR/passwd:/etc/passwd:ro" -v "$NSS_DIR/group:/etc/group:ro" \
    -e HOME=/tmp/kb-home -e USER="$USER" -e LOGNAME="$USER" \
    -e PATH=/opt/venv/bin:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/local/go/bin \
    -e PYTHONNOUSERSITE=1 -e PYTHONUNBUFFERED=1 -e HIP_VISIBLE_DEVICES="$GPU_DEVICES" \
    -e AITER_JIT_DIR="/tmp/kb-aiter-$IMAGE_KEY" \
    -e HF_HOME=/tmp/kb-hf-cache -e HF_HUB_OFFLINE=1 \
    -e SGLANG_OPT_USE_TOPK_V2=false -e SGLANG_TIMEOUT_KEEP_ALIVE=900 \
    -e AITER_USE_FLYDSL_MOE_SORTING=1 -e SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1 \
    "$IMAGE_ID" sleep infinity

printf 'Created %s from %s\n' "$CONTAINER" "$IMAGE_ID"
