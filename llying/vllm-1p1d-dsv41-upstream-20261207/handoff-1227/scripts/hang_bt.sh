#!/bin/bash
# hang_bt.sh JOBID LOG_DIR: from the login node, wait for a new decode stall line ("shm_broadcast.py:878") in LOG_DIR/decode.log,
# then (srun --overlap into the job, docker exec into the engine container) take symbolized host backtraces of every thread of
# each decode worker holding /dev/kfd with rocgdb, plus /proc/PID/maps. Why: in E1 (11-26 16:42) rank 1's CPU was stuck inside
# hipGraphLaunch (sched_yield) while its GPU was idle; py-spy shows libamdhip64 frames as bare addresses.
JOB=$1 D=$2
ts() { date -u +%FT%TZ; }
until grep -aqs 'Phase warmup progress' "$D/agentx-c704/runner.log"; do sleep 15; done
base=$(grep -ac 'shm_broadcast.py:878' "$D/decode.log")
echo "$(ts) watching $D/decode.log (baseline $base)"
while sleep 10; do
    squeue -h -j "$JOB" | grep -q . || { echo "$(ts) job gone"; exit 0; }
    n=$(grep -ac 'shm_broadcast.py:878' "$D/decode.log")
    ((n > base)) && break
done
echo "$(ts) stall seen; capturing"
mkdir -p "$D/hang-bt"
# spur allows one interactive srun per job and node: retry while another one (graph_exec_probe.sh, 11-27 E4-b) holds it.
for try in $(seq 10); do
timeout 900 srun --jobid="$JOB" --overlap -n1 bash -c '
  PID=$(docker exec lyl-dsv41-pd pgrep -f "cli.main serve .*--port 31301( |$)" | head -1)
  docker exec lyl-dsv41-pd bash -c "
    kids() { for c in \$(pgrep -P \$1); do echo \$c; kids \$c; done; }
    for p in \$(kids $PID); do
      ls -l /proc/\$p/fd 2>/dev/null | grep -q kfd || continue
      echo \"===== pid \$p\"
      cat /proc/\$p/maps > /tmp/maps-\$p.txt
      timeout 400 rocgdb -p \$p -batch -nx -iex \"set pagination off\" -ex \"info threads\" -ex \"thread apply all bt 40\" -ex detach 2>&1 | grep -v \"^\\[New LWP\"
    done"
  docker exec lyl-dsv41-pd bash -c "cat /tmp/maps-*.txt" ' > "$D/hang-bt/bt.txt" 2>&1
grep -q 'interactive session for this job is already active' "$D/hang-bt/bt.txt" || break
echo "$(ts) srun busy (try $try); retrying in 15 s"; sleep 15
done
echo "$(ts) captured $(wc -l < "$D/hang-bt/bt.txt") lines"
