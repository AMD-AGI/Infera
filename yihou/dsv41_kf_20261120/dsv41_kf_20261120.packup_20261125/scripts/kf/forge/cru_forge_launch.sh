#!/bin/bash
# ON a crusoe node (spur exec), as yihou: start one Forge campaign per OP in its own container on its own GPU.
# usage: cru_forge_launch.sh auto|fresh|resume MAX_HOURS GPU:OP [GPU:OP ...]   (credentials: ~/.yihou_forge.env, 0600, never printed)
set -uo pipefail
MODE0=${1:?auto|fresh|resume}; H=${2:?max hours}; shift 2
# auto = resume when the campaign left a run_state on NFS (restart on any crusoe node), else fresh
FR=/shared_nfs/yihou/dsv41_kf_20261120/forge
IMG=vllm/vllm-openai-rocm@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32
ENVF=$HOME/.yihou_forge.env
[ "$(stat -c %a "$ENVF")" = 600 ] || { echo "credential file must be 0600"; exit 2; }
docker image inspect "$IMG" >/dev/null 2>&1 || docker pull "$IMG" > "$FR/logs/pull.log" 2>&1
for spec in "$@"; do
  G=${spec%%:*} OP=${spec#*:} C=$FR/runs/$OP
  [[ "$OP" =~ ^mhc_seam_[a-z0-9_]+$ ]] || { echo "bad op $OP"; exit 2; }
  FORGE_ROOT=$FR bash "$FR/prep_campaign.sh" "$OP" >/dev/null
  MODE=$MODE0; [ "$MODE" = auto ] && { [ -f "$C/engine/forge_experiments/run_state.json" ] && MODE=resume || MODE=fresh; }
  case "$MODE" in fresh) ARGS="" ;; resume) ARGS="--resume" ;; *) echo "bad mode $MODE"; exit 2 ;; esac
  # a fresh campaign takes the per-op brief with prior-round results when one is staged (forge/prior/program_<op>.md)
  [ "$MODE" = fresh ] && [ -f "$FR/prior/program_$OP.md" ] && ARGS="--program-md-file $FR/prior/program_$OP.md"
  docker inspect "yihou-dsv41kf-forge-$OP" >/dev/null 2>&1 && { echo "$OP already running"; continue; }
  mkdir -p "$C/logs"
  docker run -d --rm --name "yihou-dsv41kf-forge-$OP" --network host --ipc host --user "$(id -u):$(id -g)" \
    --device /dev/kfd --device /dev/dri --group-add video $(for g in render; do getent group $g | cut -d: -f3 | sed "s/^/--group-add /"; done) --cap-add SYS_PTRACE \
    --env-file "$ENVF" -e HOME=$FR/home -e PYTHONUSERBASE=$FR/pyuser -e AKLR_KB_ROOT=$FR/aklr/harness/skills/kb \
    -e HIP_VISIBLE_DEVICES=$G -e PYTHONDONTWRITEBYTECODE=1 -v $FR:$FR -w "$C/engine" --entrypoint bash "$IMG" -c \
    "export PATH=$FR/home/.local/bin:$FR/pyuser/bin:\$PATH; python3 -m pip install --user -q -e $FR/hyperloom[forge] > $C/logs/pip.log 2>&1; \
     unset E2E_FORGE_IMPL; sh $C/engine/.infera_forge_workset/operators/$OP/run_forge.sh $ARGS --workspace $C/engine --gpu 0 --max-hours $H --model 'Claude-Opus-5.5[1m]' \
       >> $C/logs/forge.log 2>&1; echo \"forge rc=\$? ($MODE)\" >> $C/logs/forge.log" >/dev/null && echo "started $OP ($MODE) on GPU $G"
  # Stagger: baselines measured while other campaigns start (JIT, profiling) came out 1.6-2.7x too slow on 11-25 and
  # inflated every speedup; wait until this campaign has its baseline (max 15 min) before starting the next.
  if [ "$MODE" = fresh ]; then
    for _ in $(seq 90); do grep -qs baseline_measured "$C/engine/forge_experiments/events.jsonl" && break; sleep 10; done
    grep -hs baseline_measured "$C/engine/forge_experiments/events.jsonl" | tail -1
  fi
done
