#!/usr/bin/env bash
# tool2 (per-op, DSPARK MTP path) at the v226nq D topology. One model load per call; several CONC (global = 4 x B per rank).
# Usage: run_t2_grid.sh <name> <ISL> "<global CONC list>" [extra tool2 args, e.g. --export-only | --trace]
# Env: KIT_DIR WORK_DIR CONTAINER. Deletes nothing (run_t2.sh refuses existing names).
set -uo pipefail
NAME=${1:?}; ISL=${2:?}; CONCS=${3:?}; shift 3
MAXC=$(echo $CONCS | tr ' ' '\n' | sort -n | tail -1)
cd $KIT_DIR/sglang_inproc/tool2_perop/scripts
SIM="SGLANG_SIMULATE_ACC_LEN=3.51 SGLANG_SIMULATE_ACC_METHOD=match-expected SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token ${T2_ENV:-}"
ARGS_FILES=$KIT_DIR/sglang_inproc/presets/t2_nt_d.args EXTRA_ENV="$SIM" \
  bash ./run_t2.sh "$NAME" decode --ISL "$ISL" --CONC $CONCS --max-running-requests "$MAXC" --reps ${REPS:-10} "$@"
