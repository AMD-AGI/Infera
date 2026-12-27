#!/bin/bash
# graph_exec_probe.sh JOBID LOG_DIR [N=20]: mechanism check for E2 (HANDOFF 11). Once AgentX's warm-up runs, take N native
# py-spy dumps of each decode worker (/dev/kfd holders) and classify the libamdhip64 frames by offset: GraphExecSegmented::Run
# is 0x1aa5a2-0x1ab479, GraphExecClassic::Run is 0x1a6790-0x1a7375 (build 7.16.26361-25e14349f2).
JOB=$1 D=$2 N=${3:-20}
until grep -aqs 'Phase warmup progress' "$D/agentx-c704/runner.log"; do sleep 15; squeue -h -j "$JOB" | grep -q . || exit 1; done
timeout 1200 srun --jobid="$JOB" --overlap -n1 bash -c "
  PID=\$(docker exec lyl-dsv41-pd pgrep -f 'cli.main serve .*--port 31301( |\$)' | head -1)
  docker exec lyl-dsv41-pd bash -c '
    kids() { for c in \$(pgrep -P \$1); do echo \$c; kids \$c; done; }
    for p in \$(kids '\$PID'); do
      ls -l /proc/\$p/fd 2>/dev/null | grep -q kfd || continue
      base=\$(grep -m1 \"libamdhip64.so\" /proc/\$p/maps | cut -d- -f1)
      for i in \$(seq $N); do
        py-spy dump --native --pid \$p 2>/dev/null | awk -v b=\$base -v p=\$p \"/^Thread .*MainThread/{m=1;next} /^Thread /{m=0} m && /libamdhip64/{print p, \\\$1}\"
        sleep 0.5
      done
      echo base \$p \$base
    done'" 2>&1 | grep -v warning > "$D/graph-exec-probe.txt"
python3 - "$D/graph-exec-probe.txt" <<'PY'
import sys, collections
base = {}; frames = []
for l in open(sys.argv[1]):
    t = l.split()
    if t[:1] == ["base"]: base[t[1]] = int(t[2], 16)
    elif len(t) == 2 and t[1].startswith("0x"): frames.append((t[0], int(t[1], 16)))
c = collections.Counter()
for p, a in frames:
    if p not in base: continue
    o = a - base[p]
    c["segmented"] += 0x1aa5a2 <= o <= 0x1ab479
    c["classic"] += 0x1a6790 <= o <= 0x1a7375
    c["hip frames"] += 1
print("graph executor frames under decode main threads:", dict(c))
PY
