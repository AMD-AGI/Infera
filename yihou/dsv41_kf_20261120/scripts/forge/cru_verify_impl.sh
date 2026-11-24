#!/bin/bash
# ON a crusoe node (spur exec): independent re-measure of Forge candidates with the workset's own instruments
# (run_correctness.sh, run_performance.sh; default protocol and cuda_graph_replay), baseline vs --impl, one GPU, serial.
# usage: cru_verify_impl.sh TAG GPU OP:COMMIT [OP:COMMIT ...]   (COMMIT in forge/runs/<OP>/engine)
set -uo pipefail
TAG=${1:?tag}; G=${2:?gpu}; shift 2
F=/shared_nfs/yihou/dsv41_kf_20261120/forge
O=/shared_nfs/yihou/dsv41_kf_20261120/verify/$TAG; mkdir -p "$O/ws" "$O/impl"; chmod 1777 "$O"
IMG=vllm/vllm-openai-rocm@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32
[ -f "$O/ws/run_correctness.sh" ] || cp -r "$F/ws/." "$O/ws/"
chmod -R a+rwX "$O"
CMDS=""
for spec in "$@"; do
  OP=${spec%%:*} SHA=${spec#*:}
  [[ "$OP" =~ ^mhc_seam_[a-z0-9_]+$ && "$SHA" =~ ^[0-9a-f]{7,40}$ ]] || { echo "bad spec $spec"; exit 2; }
  git -C "$F/runs/$OP/engine" show "$SHA:aiter/ops/mega_mhc.py" > "$O/impl/$OP-$SHA.py" || exit 2
  I=$O/impl/$OP-$SHA.py
  for mode in base cand; do
    X=""; [ "$mode" = cand ] && X="--impl $I"
    CMDS+="./run_correctness.sh --operator $OP $X --json $O/c-$OP-$mode.json > $O/c-$OP-$mode.log 2>&1; "
    CMDS+="./run_performance.sh --operator $OP $X --json $O/p-$OP-$mode.json > $O/p-$OP-$mode.log 2>&1; "
    CMDS+="./run_performance.sh --operator $OP $X --timing cuda_graph_replay --json $O/g-$OP-$mode.json > $O/g-$OP-$mode.log 2>&1; "
  done
done
docker run -d --rm --name "yihou-dsv41kf-verify-$TAG" --network host --device /dev/kfd --device /dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=$G -e PYTHONDONTWRITEBYTECODE=1 -v "$O:$O" -w "$O/ws" --entrypoint bash "$IMG" \
  -c "$CMDS echo done > $O/DONE" >/dev/null && echo "started verify $TAG on GPU $G"
