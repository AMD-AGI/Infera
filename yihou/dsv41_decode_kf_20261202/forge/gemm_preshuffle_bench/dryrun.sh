#!/usr/bin/env bash
# CPU-only dry run of the kit on the dev host (no GPU, no docker): syntax of every script, kit hashes, schema/row
# plumbing + reference + error-bound check + (16,16) shuffle emulation per shape, and summarize.py on synthetic lanes.
# usage: bash dryrun.sh [python with torch (CPU ok)] [AKLR checkout]. Writes only under ./dryrun/. Deletes nothing.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${1:-/var/tmp/yihou/aklr_pr/gemm/venv/bin/python}
AKLR=${2:-/var/tmp/yihou/aklr_pr/gemm/AKLR}
D=$HERE/dryrun; mkdir -p "$D/fake_lanes"
rc=0
for s in run_in_ctr.sh launch_oai.sh stage_perf_apps.sh dryrun.sh; do bash -n "$HERE/$s" && echo "bash -n $s OK" || rc=1; done
if command -v shellcheck > /dev/null; then shellcheck -S warning "$HERE"/*.sh && echo "shellcheck OK" || rc=1; else echo "shellcheck: not installed"; fi
for p in bench_gemmps.py summarize.py tools/make_rows.py; do
  "$PY" -I -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$HERE/$p" && echo "parse $p OK" || rc=1
done
(cd "$HERE" && sha256sum -c --quiet inputs/SOURCES.sha256) && echo "SOURCES.sha256 OK" || rc=1
(cd /tmp && PYTHONDONTWRITEBYTECODE=1 "$PY" -I "$HERE/bench_gemmps.py" --kit "$HERE" --aklr-src "$AKLR" --dry-run) || rc=1
# summarize.py on two synthetic rows (numbers are fake; only the plumbing is checked)
"$PY" -I - "$D/fake_lanes/n1792_k5120.jsonl" <<'PY' || rc=1
import json, sys
h = {"kind": "header", "n": 1792, "k": 5120, "arms": ["forge", "aiter_ps", "aiter_plain"], "trials": 3, "image": "FAKE"}
def row(m, f, p, pl, sch):
    tr = [{"trial": t, "ms": {"forge": f, "aiter_ps": p, "aiter_plain": pl}, "order": ["forge", "aiter_ps", "aiter_plain"],
           "check": {a: {"passed": True, "snr_db": 60.0, "max_abs_err": 0.1, "finite": True} for a in ("forge", "aiter_ps", "aiter_plain")}} for t in range(3)]
    sp = lambda c, o: {"speedup": round(o / c, 4), "ratio_clamped": round(o / c, 4)}
    return {"kind": "row", "n": 1792, "k": 5120, "m": m, "in_schema": sch, "trace": {"served": 4} if sch else {"no_workload": 4},
            "forge_path": "ring", "trials": tr, "errors": {}, "aiter_log": [], "aiter_ps_row": {"kernelId": "bmm"},
            "median_us": {"forge": f * 1e3, "aiter_ps": p * 1e3, "aiter_plain": pl * 1e3},
            "all_passed": {"forge": True, "aiter_ps": True, "aiter_plain": True},
            "ratios": {"forge/aiter_ps": sp(f, p), "forge/aiter_plain": sp(f, pl), "aiter_plain/aiter_ps": sp(pl, p)},
            "secs": 1.0, "complete": True}
with open(sys.argv[1], "w") as fh:
    for rec in (h, row(6, 0.0044, 0.0050, 0.0052, True), row(84, 0.0070, 0.0065, 0.0080, False)):
        fh.write(json.dumps(rec) + "\n")
PY
"$PY" -I "$HERE/summarize.py" "$D/fake_lanes" > "$D/fake_SUMMARY.md" && grep -q "forge/aiter_ps" "$D/fake_SUMMARY.md" \
  && echo "summarize.py on synthetic lanes OK ($D/fake_SUMMARY.md)" || rc=1
echo "DRYRUN rc=$rc"
exit $rc
