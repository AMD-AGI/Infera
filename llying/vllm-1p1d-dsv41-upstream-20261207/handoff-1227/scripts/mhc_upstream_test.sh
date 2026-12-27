#!/usr/bin/env bash
# Run scripts/mhc_upstream_test.py (instr/mhc_upstream.py: upstream aiter Mega-MHC ca48ac13 -- #7818 large-M ping-pong,
# #8694 lanes 48..63 packed-FP32 hazard fix + post192/mid768, #8663, #8840 small_m -- JIT-built as
# module_vpd_mega_mhc_up_h5120) on ONE GPU of this node inside the engine image. Sections: 0 build/load, R routing via
# vLLM's entry points, C correctness vs fp64 + stock (T 963,1152,2048,16384,32768 + new-variant T), H the #8694 hazard
# (concurrent MFMA kernel on another stream; stock vs upstream), T timing per seam + P / D ms/step estimates.
# Prints "RESULT PASS|FAIL" last; on PASS copies the .so + stamp + PASS.json to instr/vendor/mega-mhc-upstream/prebuilt/
# (arms/k49-k45-mhcup.sh requires PASS.json). Log: logs/mhc-upstream-test/<name>.log. Takes ~15-40 min (the JIT build of
# the module is most of it).
#   GPU=<i> bash scripts/mhc_upstream_test.sh <name> [--sections RC] [VAR=value ...]
#   (on a job node: srun --jobid=<job> --overlap -w <node> -N1 env GPU=7 bash scripts/mhc_upstream_test.sh <name>)
# VAR=value pairs go into the container: SECTIONS (RCHT), TS, EXTRA_TS, MODES, DTYPES, HAZ_TS, HAZ_REPS (40),
# HOG (mfma,gemm), HOG_WG_PER_CU (2), REPS, ROUNDS, MIN_BYTES, GATE_TOL, REBUILD (0), SAVE_PREBUILT (1).
# $W is mounted read-only except the prebuilt/ dir; the model dir (layer-2 hc_ffn weights) read-only at the same path.
set -uo pipefail
W=/shared_nfs/liyingli/vllm-pd-dpsk/w-up
NAME=${1:?usage: GPU=<i> bash scripts/mhc_upstream_test.sh <name> [VAR=value ...]}; shift
GPU=${GPU:?set GPU=<i> (one HIP index 0-7)}
[[ $GPU =~ ^[0-7]$ ]] || { echo "GPU=$GPU: need one index 0-7" >&2; exit 2; }
_img=${IMAGE:-}
source "$W/scripts/env.sh"  # IMAGE (the engine image), MODEL_SRC; an IMAGE from the caller wins
IMAGE=${_img:-$IMAGE}
# --sections RC (e.g. rerun build + R + C after H / T passed; pair with H_PREV=<earlier log name>) == SECTIONS=RC
envs=(); while (($#)); do
    if [[ $1 == --sections ]]; then envs+=(-e "SECTIONS=${2:?--sections needs a value}"); shift 2; continue; fi
    [[ $1 == *=* ]] || { echo "bad VAR=value: $1" >&2; exit 2; }; envs+=(-e "$1"); shift
done
gids=(); for g in video render; do gid=$(getent group "$g" | cut -d: -f3); [ -n "$gid" ] && gids+=(--group-add "$gid"); done
V=$W/instr/vendor/mega-mhc-upstream
mkdir -p "$V/prebuilt"
LOG=$W/logs/mhc-upstream-test/$NAME.log
mkdir -p "$(dirname "$LOG")"
echo "mhc_upstream_test $NAME: GPU=$GPU image $IMAGE env ${envs[*]:-none} -> $LOG"
timeout 5400 docker run --rm --name "lyl-mhcup-$NAME" --device /dev/kfd --device /dev/dri "${gids[@]}" \
    --network host --ipc host --memory 160g -e HIP_VISIBLE_DEVICES="$GPU" -e PYTHONPATH= -e PYTHONDONTWRITEBYTECODE=1 \
    -e MODEL_DIR="$MODEL_SRC" -e VPD_MHC_UPSTREAM_DIR="$V" "${envs[@]}" -v "$W:$W:ro" -v "$V/prebuilt:$V/prebuilt" \
    -v "$MODEL_SRC:$MODEL_SRC:ro" -w /tmp --entrypoint python3 "$IMAGE" -u "$W/scripts/mhc_upstream_test.py" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
docker rm -f "lyl-mhcup-$NAME" >/dev/null 2>&1
grep -q "^RESULT PASS" "$LOG" && exit 0
echo "mhc_upstream_test $NAME: no RESULT PASS (docker rc $rc)" >&2
exit 1
