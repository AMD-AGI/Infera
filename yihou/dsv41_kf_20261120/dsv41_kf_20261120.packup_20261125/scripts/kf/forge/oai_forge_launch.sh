#!/bin/bash
# ON an openai node (ssh, inside our pool job): start or resume one Forge campaign per GPU:OP. The crusoe campaign tree
# (/perf_apps/yihou/dsv41_kf_20261120/forge_cru) is mounted at its original crusoe path so recorded state paths resolve.
# usage: oai_forge_launch.sh fresh|resume MAX_HOURS GPU:OP [GPU:OP ...]   (credentials: ~/.yihou_forge.env 0600)
set -uo pipefail
MODE=${1:?fresh|resume}; H=${2:?hours}; shift 2
HOSTFR=/perf_apps/yihou/dsv41_kf_20261120/forge_cru
FR=/shared_nfs/yihou/dsv41_kf_20261120/forge
IMG=vllm/vllm-openai-rocm@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32
ENVF=$HOME/.yihou_forge.env
[ "$(stat -c %a "$ENVF")" = 600 ] || { echo "credential file must be 0600"; exit 2; }
docker image inspect "$IMG" >/dev/null 2>&1 || docker pull "$IMG" > "$HOSTFR/logs/pull.log" 2>&1
RG=$(getent group render | cut -d: -f3)
for spec in "$@"; do
  G=${spec%%:*} OP=${spec#*:} C=$FR/runs/$OP
  [[ "$OP" =~ ^mhc_seam_[a-z0-9_]+$ ]] || { echo "bad op $OP"; exit 2; }
  [ -d "$HOSTFR/runs/$OP/engine" ] || FORGE_ROOT=$HOSTFR bash "$HOSTFR/prep_campaign.sh" "$OP" >/dev/null
  mkdir -p "$HOSTFR/runs/$OP/logs"
  if [ "$MODE" = resume ]; then ARGS="--resume"; else ARGS=""; fi
  docker run -d --rm --name "yihou-dsv41kf-forge-$OP" --network host --ipc host --user "$(id -u):$(id -g)" \
    --device /dev/kfd --device /dev/dri --group-add video ${RG:+--group-add $RG} --cap-add SYS_PTRACE \
    --env-file "$ENVF" -e HOME=$FR/home -e PYTHONUSERBASE=$FR/pyuser -e AKLR_KB_ROOT=$FR/aklr/harness/skills/kb \
    -e HIP_VISIBLE_DEVICES=$G -e PYTHONDONTWRITEBYTECODE=1 -v $HOSTFR:$FR -w "$C/engine" --entrypoint bash "$IMG" -c \
    "export PATH=$FR/home/.local/bin:$FR/pyuser/bin:\$PATH; python3 -m pip install --user -q -e $FR/hyperloom[forge] > $C/logs/pip.log 2>&1; \
     sh $C/ws/operators/$OP/run_forge.sh $ARGS --workspace $C/engine --gpu 0 --max-hours $H --model 'Claude-Opus-5.5[1m]' \
       >> $C/logs/forge.log 2>&1; echo \"forge rc=\$? ($MODE)\" >> $C/logs/forge.log" >/dev/null && echo "started $OP ($MODE) on GPU $G"
done
