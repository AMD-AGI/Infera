#!/usr/bin/env bash
# Checks that this machine can run InferaSim projections, and says what to fix.
# Run it inside the Python environment you will use:
#   bash scripts/check_env.sh           # checks only
#   bash scripts/check_env.sh --smoke   # also runs a ~2 s CPU-only projection
set -u

failed=0
ok()   { printf '  OK    %s\n' "$*"; }
fix()  { printf '  FIX   %s\n' "$*"; failed=1; }
note() { printf '  NOTE  %s\n' "$*"; }

echo "InferaSim environment check"

# ROCm is not always at /opt/rocm: versioned /opt/rocm-X.Y.Z installs, $ROCM_PATH,
# and pip-installed SDKs that only put hipconfig on PATH are all common.
is_rocm_root() {
  [ -n "$1" ] && [ -d "$1" ] || return 1
  [ -f "$1/.info/version" ] || [ -x "$1/bin/hipconfig" ] || ls "$1"/lib/libamdhip64.so* >/dev/null 2>&1
}
rocm_root=""
for d in "${ROCM_PATH:-}" "${ROCM_HOME:-}" "${HIP_PATH:-}" /opt/rocm $(ls -d /opt/rocm-* 2>/dev/null | sort -V -r); do
  if is_rocm_root "$d"; then
    rocm_root=$d
    break
  fi
done
# hipconfig echoes $ROCM_PATH back even when it is wrong, so check its answer too.
if [ -z "$rocm_root" ] && command -v hipconfig >/dev/null 2>&1; then
  d=$(hipconfig --rocmpath 2>/dev/null || true)
  is_rocm_root "$d" && rocm_root=$d
fi
if [ -n "$rocm_root" ]; then
  if [ -f "$rocm_root/.info/version" ]; then
    rocm_version=$(cat "$rocm_root/.info/version")
  elif [ -x "$rocm_root/bin/hipconfig" ]; then
    rocm_version="HIP $("$rocm_root/bin/hipconfig" --version 2>/dev/null)"
  else
    rocm_version="(version unknown)"
  fi
  ok "ROCm $rocm_version at $rocm_root"
fi

py=$(command -v python || command -v python3 || true)
origami_ok=0
if [ -z "$py" ]; then
  fix "no python on PATH"
else
  pyver=$("$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  if "$py" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    ok "Python $pyver ($py)"
  else
    fix "Python $pyver: the rocm-origami bindings need Python 3.12 or newer"
  fi

  if ver=$("$py" -c 'from importlib.metadata import version; print(version("amd-infera"))' 2>/dev/null); then
    ok "amd-infera $ver"
  else
    fix 'amd-infera missing: python -m pip install "amd-infera[projection]==0.3.4"'
  fi

  if err=$("$py" -c 'import origami' 2>&1); then
    ok "origami imports"
    origami_ok=1
  elif printf '%s' "$err" | grep -q 'cannot open shared object'; then
    fix "origami is installed but liborigami.so is not on the library path:"
    note "  export LD_LIBRARY_PATH=<origami-prefix>/lib:\$LD_LIBRARY_PATH"
  else
    fix "origami missing; every projection fails without it (reference.md, Install)"
  fi

  examples=$("$py" -c 'import infera, os; print(os.path.join(os.path.dirname(infera.__file__), "projection", "examples"))' 2>/dev/null || true)
  if [ -n "$examples" ] && [ -d "$examples" ]; then
    ok "shipped examples: $examples"
  fi
fi

if [ -z "$rocm_root" ]; then
  if [ "$origami_ok" -eq 1 ]; then
    note "no ROCm install found; projections only need Origami, which imports. ROCm is needed to build Origami and to harvest anchors on GPUs"
  else
    fix "no ROCm found (checked \$ROCM_PATH, \$ROCM_HOME, \$HIP_PATH, /opt/rocm, /opt/rocm-*, hipconfig on PATH); Origami builds against HIP from a ROCm install"
  fi
fi

for cmd in inferasim inferasim-tune; do
  if command -v "$cmd" >/dev/null; then ok "$cmd on PATH"; else fix "$cmd not on PATH; activate the environment with amd-infera"; fi
done

if [ "$origami_ok" -eq 0 ] && [ -n "$rocm_root" ]; then
  if ls "$rocm_root"/lib/liborigami.so* >/dev/null 2>&1; then
    note "this ROCm ships liborigami, so only the Python bindings are missing"
  else
    note "this ROCm has no liborigami; build rocm-libraries/shared/origami first (reference.md)"
  fi
fi

if [ "${1:-}" = "--smoke" ]; then
  if [ "$failed" -ne 0 ]; then
    echo "Skipping the smoke test until the FIX items are resolved."
  else
    log=$(mktemp)
    if inferasim inference --config "$examples/workloads/deepseek_r1-FP8-serving.yaml" \
         --inference-mode performance --serving-model continuous \
         --input-len 1024 --output-len 1024 --max-concurrency 32 \
         --gpu-arch mi355x --hbm-capacity-gb 288 --profiling-mode simulate >"$log" 2>&1 \
       && grep -q 'Performance Projection' "$log"; then
      ok "smoke projection ran: $(grep -m1 'TTFT' "$log" | tr -s ' ')"
    else
      fix "smoke projection failed; last lines:"
      tail -5 "$log"
    fi
    rm -f "$log"
  fi
fi

if [ "$failed" -eq 0 ]; then
  echo "Ready."
else
  echo "Fix the FIX items, then re-run."
  exit 1
fi
