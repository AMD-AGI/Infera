#!/usr/bin/env bash
# Run scripts/mhc_test.py (instr/mhc_l0_mega.py: DSV4.1 layer-0 mHC entry seam on Mega-MHC; plus the expand-copy and
# post-seam microbenches of analysis/mhc-speedup.zh-CN.md) on ONE GPU of this node inside the engine image.
# Section A checks numerics / graph replay of the layer-0 patch vs an fp64 reference and the stock TileLang path and
# times both; B times the hc expand copy; C sweeps the post seam (stock Mega-MHC vs generic split_k vs FlyDSL
# Mega-MHC) at the P (32k) and D (963..2048 rows) token counts. Prints "RESULT PASS|FAIL" last (section A gate) and
# "RESULT l0 / expand / seam / step ..." lines; log also in logs/mhc-test/<name>.log. Takes ~10-25 min (FlyDSL JIT).
#   GPU=<i> bash scripts/mhc_test.sh <name> [VAR=value ...]
#   (on a job node: srun --jobid=<job> --overlap -w <node> -N1 env GPU=7 bash scripts/mhc_test.sh <name>)
# VAR=value pairs go into the container: SECTIONS (ABC), L0_TS (963,1152,4096,32768), SWEEP_TS
# (963,1024,1056,1152,1280,1536,2048,4096,16384,32768), GEN_SPLITS (2,4,5,8), FLY (1), FLY_CFGS (JSON list),
# DTYPES (bf16,mxfp8), REPS (20), ROUNDS (5), MIN_BYTES (6e8), GATE_TOL (5e-5), VPD_MHC_L0_EXPAND (expand|cat).
# $W is mounted read-only; the model dir (layer-0/2 hc weights, norms, embedding rows) read-only at the same path.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
NAME=${1:?usage: GPU=<i> bash scripts/mhc_test.sh <name> [VAR=value ...]}; shift
GPU=${GPU:?set GPU=<i> (one HIP index 0-7)}
[[ $GPU =~ ^[0-7]$ ]] || { echo "GPU=$GPU: need one index 0-7" >&2; exit 2; }
_img=${IMAGE:-}
source "$W/scripts/env.sh"  # IMAGE (the engine image), MODEL_SRC; an IMAGE from the caller wins
IMAGE=${_img:-$IMAGE}
envs=(); for kv in "$@"; do [[ $kv == *=* ]] || { echo "bad VAR=value: $kv" >&2; exit 2; }; envs+=(-e "$kv"); done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
LOG=$W/logs/mhc-test/$NAME.log
mkdir -p "$(dirname "$LOG")"
echo "mhc_test $NAME: GPU=$GPU image $IMAGE env ${*:-none} -> $LOG"
timeout 3600 docker run --rm --name "lyl-mhct-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" \
    --network host --ipc host --memory 120g -e HIP_VISIBLE_DEVICES="$GPU" -e PYTHONPATH= -e PYTHONDONTWRITEBYTECODE=1 \
    -e MODEL_DIR="$MODEL_SRC" "${envs[@]}" -v "$W:$W:ro" -v "$MODEL_SRC:$MODEL_SRC:ro" -w /tmp \
    --entrypoint python3 "$IMAGE" -u "$W/scripts/mhc_test.py" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
docker rm -f "lyl-mhct-$NAME" >/dev/null 2>&1
grep -q "^RESULT PASS" "$LOG" && exit 0
echo "mhc_test $NAME: no RESULT PASS (docker rc $rc)" >&2
exit 1
