#!/usr/bin/env bash
# guard_run (desensitized copy of the campaign's guard, 2026-10-24 v2): while a run is in its AgentX PROFILING
# phase, stop OUR AgentX client container if the decode logs no "Decode batch" line for 300 s, or logs an HSA/HIP
# fatal. The run wrapper (run_point.sh) then saves logs and stops the stack as usual. Touches nothing else.
# v2: arm only after "Phase profiling (profiling) started" - during warm-up the decode logged no batch lines for
# ~19 min (warm-up requests are max_tokens=1); v1 armed at start and stopped a healthy run in warm-up.
# Usage: guard_run.sh <run-tag>     (expects ${WORK}/run_point.<run-tag>.log written by run_point.sh)
# Placeholders: ${WORK}, ${DECODE_NODE}, ${CTR} (container name prefix, e.g. <tag>-llr).
D=${WORK:?}; L=$D/run_point.$1.log
ts(){ date -u +%FT%TZ; }
for i in $(seq 1 960); do
  grep -q "Phase profiling (profiling) started" "$L" 2>/dev/null && break
  grep -q "agentx rc=" "$L" 2>/dev/null && { echo "$(ts) run ended before profiling"; exit 0; }
  sleep 15
done
grep -q "Phase profiling (profiling) started" "$L" || { echo "$(ts) no profiling phase seen"; exit 0; }
echo "$(ts) armed (profiling phase started)"
sleep 300
while ! grep -q "agentx rc=" "$L"; do
  n=$(ssh -n -o BatchMode=yes "${DECODE_NODE:?}" "docker logs --since 300s ${CTR:?}-decode 2>&1 | grep -c 'Decode batch'")
  f=$(ssh -n -o BatchMode=yes "${DECODE_NODE}" "docker logs --since 90s ${CTR}-decode 2>&1 | grep -c -E 'HSA_STATUS_ERROR|Memory access fault|Fatal Python error'")
  if [[ "${n:-x}" == 0 || ( -n "$f" && "$f" != 0 ) ]]; then
    echo "$(ts) GUARD: decode batches in 300 s=$n fatal lines=$f -> docker stop ${CTR}-agentx"
    docker stop -t 30 "${CTR}-agentx"; break
  fi
  sleep 60
done
echo "$(ts) GUARD_DONE"
