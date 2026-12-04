#!/usr/bin/env bash
# Runs INSIDE a container of $IMG (started by validate_op.sh). Mirrors AKLR CI (.github/workflows/ci.yaml @61fb0fce4,
# step "Run unit tests ... and validation on a GPU node") for one checkout, plus the PR command of CONTRIBUTING.md.
#   mode pr     : aklr validate --base origin/main --validators audit,bench <schemas this branch adds/changes>
#                 (CONTRIBUTING.md:36-44 local validation; AITER = $AITER: stack -> stack.json aiter installed as CI does)
#   mode sglang : CI sglang-test: image as shipped + `pip install -e .`; pytest tests/plugins/sglang;
#                 validate --under aklr/plugins/sglang; validate --under aklr/plugins/aiter --no-timing
#   mode aiter  : CI aiter-test: stack aiter over the image; pytest tests/core tests/plugins/aiter tests/benchmarks;
#                 validate --under aklr/plugins/aiter
# Coverage instrumentation of CI is left out (it does not change pass/fail or timings it reports after `unset`).
# Usage: val_in_ctr.sh <src dir> <report dir> <mode> <aiter image|stack>
set -euo pipefail
src=$1 reports=$2 mode=$3 aiter=${4:-image}
state=/w/state/$(basename "$reports"); mkdir -p "$state" "$reports/test-reports"
cache=$state/cache; mkdir -p "$cache"
cd "$src"
export PYTHONDONTWRITEBYTECODE=1
git config --global --add safe.directory '*'
GPU_ARCHS=$(python3 -c 'import torch; assert torch.version.hip and torch.cuda.is_available(), "no ROCm GPU"; print(";".join(sorted({torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] for i in range(torch.cuda.device_count())})))')
echo "GPU_ARCHS=$GPU_ARCHS devices=$(python3 -c 'import torch; print(torch.cuda.device_count())') head=$(git rev-parse HEAD) base=$(git rev-parse origin/main)"
export GPU_ARCHS FLYDSL_RUNTIME_CACHE_DIR=$cache/flydsl-runtime FLYDSL_AUTOTUNE_CACHE_DIR=$cache/flydsl-autotune \
  TRITON_CACHE_DIR=$cache/triton XDG_CACHE_HOME=$cache/xdg AKLR_KERNEL_CACHE_DIR=$cache/aklr-kernels
export TMPDIR=$state

case $mode in pr|sglang|aiter) ;; *) echo "bad mode $mode"; exit 2 ;; esac
[[ $mode == aiter ]] && aiter=stack
[[ $mode == sglang ]] && aiter=image

if [[ $aiter == stack ]]; then
  echo '== Install the baseline AITER and AKLR'
  export AITER_JIT_DIR=$cache/aiter-jit
  image_triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
  AITER_USE_SYSTEM_TRITON=1 python3 -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$STACK_AITER"
  python3 -m pip install -e .
  triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
  [[ $triton == "$image_triton" ]] || { echo "ERROR The image's Triton $image_triton became $triton"; exit 1; }
  AKLR_BASELINE_AITER=$STACK_AITER python3 - <<'PY'
import json, os
from importlib.metadata import distribution, version
from pathlib import Path
import aiter
dist = distribution("amd-aiter")
installed = Path(dist.locate_file("aiter/__init__.py")).resolve()
assert Path(aiter.__file__).resolve() == installed, aiter.__file__
commit = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == os.environ["AKLR_BASELINE_AITER"], commit
print("amd-aiter", version("amd-aiter"), "at", installed, "flydsl", version("flydsl"))
PY
else
  echo '== Install AKLR'
  python3 -m pip install -e .
fi
python3 -m pip install 'pytest-timeout==2.4.0' 'expecttest==0.3.0' > /dev/null

rc_tests=0 rc_val=0 rc_chk=0
case $mode in
  sglang) TESTS="tests/plugins/sglang" ;;
  aiter)  TESTS="tests/core tests/plugins/aiter tests/benchmarks" ;;
  pr)     TESTS="" ;;
esac
if [[ -n $TESTS ]]; then
  echo "== pytest $TESTS"
  # shellcheck disable=SC2086
  timeout -k 60s 45m python3 -m pytest -v $TESTS --timeout=600 --timeout-method=thread \
    --junitxml="$reports/test-reports/aklr.xml" 2>&1 | tee "$reports/test-reports/aklr.log" || rc_tests=$?
  echo "pytest rc=$rc_tests"
fi

case $mode in
  pr)
    mapfile -t schemas < <(git diff --name-only --diff-filter=AM origin/main...HEAD -- ':(glob)aklr/plugins/**/impls/**/*.json' | sort -u)
    echo "== schemas changed vs origin/main: ${#schemas[@]}"; printf '  %s\n' "${schemas[@]}"
    if (( ${#schemas[@]} )); then
      python3 -m aklr validate --base origin/main --validators audit,bench --out "$reports/validation-report" "${schemas[@]}" \
        2>&1 | tee "$reports/validation-report.log" || rc_val=$?
    else
      echo "no schema in this branch: nothing to validate"; rc_val=3
    fi ;;
  sglang)
    python3 -m aklr validate --base origin/main --under aklr/plugins/sglang --out "$reports/validation-report" \
      2>&1 | tee "$reports/validation-report.log" || rc_val=$?
    python3 -m aklr validate --base origin/main --under aklr/plugins/aiter --no-timing --out "$reports/validation-check" \
      2>&1 | tee "$reports/validation-check.log" || rc_chk=$? ;;
  aiter)
    python3 -m aklr validate --base origin/main --under aklr/plugins/aiter --out "$reports/validation-report" \
      2>&1 | tee "$reports/validation-report.log" || rc_val=$?
    ;;
esac
# Measurements validate wrote back into the checkout (the e2e "on" arm serves them, as #469 did).
git diff --stat > "$reports/measured_writeback.stat" || true
git diff > "$reports/measured_writeback.diff" || true
echo "RESULT mode=$mode aiter=$aiter tests=$rc_tests validate=$rc_val check=$rc_chk" | tee "$reports/RESULT"
for r in "$reports"/validation-*/report.md; do [[ -f $r ]] && { echo "--- $r"; head -5 "$r"; }; done
exit $(( rc_tests || rc_val || rc_chk ))
