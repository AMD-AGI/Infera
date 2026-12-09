#!/usr/bin/env bash
# CPU-only dry run on the dev host (no GPU, no docker): script syntax, kit hashes, mxqk_check.py --dry-run on both AKLR
# trees (PR head and F1), summarize.py on a synthetic run dir. usage: bash dryrun.sh [python] [PR tree] [F1 tree].
# Writes only under ./dryrun/. Deletes nothing.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${1:-/var/tmp/yihou/aklr_pr/gemm/venv/bin/python}
PR=${2:-/var/tmp/yihou/smla_gap_20261208/AKLR_512}; F1=${3:-/var/tmp/yihou/smla_gap_20261208/AKLR_f1}
D=$HERE/dryrun/$(date -u +%Y%m%d-%H%M%S); mkdir -p "$D/tmp" "$D/fake_out"
rc=0
for s in run_in_ctr.sh launch_oai.sh wait_done.sh stage_perf_apps.sh dryrun.sh; do bash -n "$HERE/$s" && echo "bash -n $s OK" || rc=1; done
for p in mxqk_check.py summarize.py; do "$PY" -I -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$HERE/$p" && echo "parse $p OK" || rc=1; done
(cd "$HERE" && sha256sum -c --quiet SOURCES.sha256) && echo "SOURCES.sha256 OK" || rc=1
for T in "$PR" "$F1"; do
  echo "== mxqk_check --dry-run on $T"
  (cd "$D" && TMPDIR=$D/tmp PYTHONDONTWRITEBYTECODE=1 "$PY" -I "$HERE/mxqk_check.py" --aklr-src "$T" --dry-run) > "$D/dry_$(basename "$T").log" 2>&1 \
    && tail -1 "$D/dry_$(basename "$T").log" || { rc=1; tail -5 "$D/dry_$(basename "$T").log"; }
done
"$PY" -I - "$D/fake_out" <<'PY' || rc=1
import json, sys, pathlib
o = pathlib.Path(sys.argv[1])
recs = [{"kind": "header", "device": "FAKE", "host": "FAKE", "image": "FAKE"}]
for t in range(2):
    c = {k: {"mx_on": {"passed": False, "snr_db": 5.0}, "mx_off": {"passed": True, "snr_db": 40.0}, "on_vs_off": {"snr_db": 5.0}}
         for k in ("base", "q_no384", "kexp127")}
    recs.append({"kind": "row", "schema": "inv_rope", "n_tokens": 180, "trial": t, "cases": c,
                 "ms": {"mx_on": 0.050, "mx_off": 0.052}, "errors": {}})
(o / "mxqk_inv_rope.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
(o / "lanes.rc").write_text("fake 0\n")
PY
"$PY" -I "$HERE/summarize.py" "$D/fake_out" > "$D/fake_SUMMARY.md" && grep -c "inv_rope" "$D/fake_SUMMARY.md" > /dev/null && echo "summarize OK ($D/fake_SUMMARY.md)" || rc=1
echo "DRYRUN rc=$rc"
exit $rc
