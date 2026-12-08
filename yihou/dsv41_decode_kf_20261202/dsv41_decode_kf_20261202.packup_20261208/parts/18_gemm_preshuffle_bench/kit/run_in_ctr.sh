#!/usr/bin/env bash
# Runs INSIDE the container yihou-dsv41-gemmps (started by launch_oai.sh). One bench lane per (N, K), each on its own GPU
# of $LANE_GPUS (container-visible indices), lanes on the same GPU run one after another. Then summarize.
# Layout inside: /kit (this kit, ro), /w/aklr_src (AKLR 600448ee5 tree, ro), /out (results, rw), /cache (rw).
# Env: LANE_GPUS (default 0,1,2,3,4), BENCH_ARGS (extra args for bench_gemmps.py, e.g. "--max-m 256" or
#      "--arms forge,aiter_ps,aiter_plain,aklr_port"), DEADLINE_MIN (per lane, default 0 = none). Deletes nothing.
set -uo pipefail
LANE_GPUS=${LANE_GPUS:-0,1,2,3,4}
BENCH_ARGS=${BENCH_ARGS:-}
DEADLINE_MIN=${DEADLINE_MIN:-0}
mkdir -p /out/lanes /cache/triton /cache/xdg /cache/flydsl-runtime /cache/flydsl-autotune /cache/aklr-kernels /cache/tmp
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 TMPDIR=/cache/tmp \
  TRITON_CACHE_DIR=/cache/triton XDG_CACHE_HOME=/cache/xdg FLYDSL_RUNTIME_CACHE_DIR=/cache/flydsl-runtime \
  FLYDSL_AUTOTUNE_CACHE_DIR=/cache/flydsl-autotune AKLR_KERNEL_CACHE_DIR=/cache/aklr-kernels \
  AKLR_SGLANG_PLUGIN=0 AKLR_VLLM_PLUGIN=0 AKLR_AITER_PLUGIN=0 AKLR_TRACE=0
# AITER_JIT_DIR is left at the image default on purpose: its prebuilt JIT modules are used, none rebuilt into /cache.
say() { echo "$(date -u +%FT%TZ) [gemmps ctr] $*" | tee -a /out/ctr.log; }

say "start LANE_GPUS=$LANE_GPUS BENCH_ARGS='$BENCH_ARGS' DEADLINE_MIN=$DEADLINE_MIN"
python3 - <<'PY' 2>&1 | tee -a /out/env.txt
import importlib.metadata as md, torch, triton, sys
print("python", sys.version.split()[0], "torch", torch.__version__, "hip", torch.version.hip, "triton", triton.__version__)
for d in ("amd-aiter", "flydsl", "sglang", "pydantic"):
    try:
        print(d, md.version(d))
    except Exception as e:
        print(d, "missing", e)
print("gpus", torch.cuda.device_count(), [torch.cuda.get_device_properties(i).gcnArchName for i in range(torch.cuda.device_count())])
PY
python3 -I /kit/bench_gemmps.py --kit /kit --aklr-src /w/aklr_src --dry-run > /out/dryrun_in_ctr.log 2>&1 \
  || { say "STOP: in-container dry run failed (see /out/dryrun_in_ctr.log)"; exit 1; }
say "in-container dry run OK"

IFS=, read -r -a G <<< "$LANE_GPUS"
# heaviest first: N32768 K1280, N5120 K8192, N4608 K5120, N5120 K2304, N1792 K5120
SHAPES=("32768 1280" "5120 8192" "4608 5120" "5120 2304" "1792 5120")
declare -A QUEUE
for i in "${!SHAPES[@]}"; do g=${G[$((i % ${#G[@]}))]}; QUEUE[$g]="${QUEUE[$g]:-}${SHAPES[$i]};"; done
pids=()
for g in "${G[@]}"; do
  [ -n "${QUEUE[$g]:-}" ] || continue
  (
    IFS=';' read -r -a mine <<< "${QUEUE[$g]}"
    for nk in "${mine[@]}"; do
      [ -n "$nk" ] || continue
      read -r n k <<< "$nk"
      say "lane gpu $g: N$n K$k start"
      # shellcheck disable=SC2086
      HIP_VISIBLE_DEVICES=$g python3 -I /kit/bench_gemmps.py --kit /kit --aklr-src /w/aklr_src --n "$n" --k "$k" \
        --out "/out/lanes/n${n}_k${k}.jsonl" --deadline-min "$DEADLINE_MIN" $BENCH_ARGS \
        > "/out/lanes/n${n}_k${k}.log" 2>&1
      say "lane gpu $g: N$n K$k rc=$?"
    done
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
python3 -I /kit/summarize.py /out/lanes > /out/SUMMARY.md 2> /out/summarize.err || say "summarize failed (see /out/summarize.err)"
say "done; /out/SUMMARY.md"
