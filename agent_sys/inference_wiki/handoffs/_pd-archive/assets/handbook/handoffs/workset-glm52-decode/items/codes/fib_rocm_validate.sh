#!/usr/bin/env bash
# Validate a FlashInfer-Trace workset on ROCm (as done for the GLM-5.2 decode workset, 2026-10-15/19).
#
# flashinfer-bench (fib) imports the CUDA `flashinfer` package only for CUPTI timing (bench/timing.py).
# A raising stub `flashinfer.testing` lets everything except timing import on ROCm:
#   - `validate --disable-gpu`: layout / definition / workload / solution / trace structure;
#   - reference execution through fib's own evaluator path (resolve_evaluator(def).build_baseline),
#     which also builds fib's inputs (incl. the DSA-indexer evaluator's fp8 K-cache packing).
# Timing solutions on ROCm needs a CUDA-event timer in place of CUPTI (not built).
#
# GLM-5.2 result: 13/13 definitions ok, 80 workloads valid, only warning "no baseline solution";
# references 80/80 ok, max 11.6 s and 54 GB per workload on one MI355X.
#
# Run inside the production container (torch + the engine's kernels present). Arguments:
#   $1 = dataset dir, $2 = flashinfer-bench source checkout (tested at 15618a67), $3 = scratch dir.
set -euo pipefail
DATASET=${1:?dataset dir}
FIB_SRC=${2:?flashinfer-bench checkout}
SCR=${3:-${WORK:?set WORK}/fib}

mkdir -p "$SCR/fib-py" "$SCR/fib-shim/flashinfer" "$SCR/validate"
pip install --no-deps --no-build-isolation --target "$SCR/fib-py" "$FIB_SRC"
touch "$SCR/fib-shim/flashinfer/__init__.py"
printf 'def bench_gpu_time_with_cupti(*a, **k):\n    raise NotImplementedError\n' > "$SCR/fib-shim/flashinfer/testing.py"

cd "$SCR"
PYTHONPATH="$SCR/fib-py:$SCR/fib-shim" python3 -m flashinfer_bench validate \
    --dataset "$DATASET" --disable-gpu --output-folder "$SCR/validate"

# Reference execution: the phase-2 script run_references (not copied here; it loops over every
# definition's workloads, calls fib's resolve_evaluator(definition).build_baseline(...), runs the
# reference untimed and records finiteness / non-zero / index-validity checks per workload).
# Minimal equivalent, to be filled with your fib version's evaluator API:
#   PYTHONPATH="$SCR/fib-py:$SCR/fib-shim" python3 run_references.py --dataset "$DATASET" --out "$SCR/references.json"
