#!/bin/bash
# pfull_run.sh LOG_DIR [CONC]: pfull_steps.py over the scored hour (T0 = AIPerf "Phase profiling (profiling) started").
d=$1; c=${2:-704}
ax=$d/agentx-c$c/result/conc_$c/aiperf_artifacts/logs/aiperf.log
T0=$(python3 - "$ax" <<'PY'
import re, sys, datetime
for line in open(sys.argv[1], errors="replace"):
    if "Phase profiling (profiling) started" in line:
        ts = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)", line).group(1)
        print(datetime.datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=datetime.timezone.utc).timestamp()); break
PY
)
[[ -n "$T0" ]] || { echo "no scored window in $ax"; exit 1; }
echo "$d T0=$T0"
T1=$(python3 -c "print($T0 + ${DURATION:-3600})"); T0=$(python3 -c "print($T0 + ${ANALYSIS_SKIP_S:-0})")
python3 "$(dirname "$0")/pfull_steps.py" "$d/steplog-p" "$T0" "$T1"
