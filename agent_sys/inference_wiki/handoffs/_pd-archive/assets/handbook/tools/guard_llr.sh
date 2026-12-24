#!/usr/bin/env bash
# guard_llr - unattended-run guard (handoff:tools node run-supervision).
# Purpose : while a run_llr.sh round is in its AgentX PROFILING phase, stop OUR AgentX client container
#           (${CTR}-agentx, docker stop) if the decode container ${CTR}-decode on the decode node logs no
#           "Decode batch" line for 300 s, or logs an HSA/HIP fatal (HSA_STATUS_ERROR / Memory access fault /
#           Fatal Python error) in the last 90 s. run_llr.sh then saves logs and stops the stack as usual.
#           Touches nothing else.
#           v2: arms only after "Phase profiling (profiling) started" appears in the run_llr log - during warm-up the
#           decode logged no batch lines for ~19 min in the source campaign, and v1 stopped a run in warm-up by mistake.
# Inputs  : argv[1] = run tag (the run_llr log is ${WORK}/run_llr.<tag>.log). Env: WORK, DECODE_SSH (ssh target of the
#           decode node), CTR (container prefix, default pd-llr). Run ON the prefill node (where ${CTR}-agentx runs).
# Outputs : stdout ("armed", "GUARD: ..." when it fires, "GUARD_DONE").
# Origin  : pack-up llrepro-c104-tail (2026-10-28), scripts/guard_llr (identical since 10-24). Desensitized: workspace
#           path -> ${WORK}, decode host -> ${DECODE_SSH}, user-named container prefix -> ${CTR}; log file name
#           run_llr.<tag>.log (was run_llr.<tag>.<user>.log); logic unchanged.
# usage   : WORK=... DECODE_SSH=... CTR=... bash guard_llr.sh <tag>
: "${WORK:?set WORK}"; : "${DECODE_SSH:?set DECODE_SSH}"; CTR=${CTR:-pd-llr}
D=$WORK; L=$D/run_llr.$1.log
ts(){ date -u +%FT%TZ; }
for i in $(seq 1 960); do grep -q "Phase profiling (profiling) started" $L 2>/dev/null && break; grep -q "agentx rc=" $L 2>/dev/null && { echo "$(ts) run ended before profiling"; exit 0; }; sleep 15; done
grep -q "Phase profiling (profiling) started" $L || { echo "$(ts) no profiling phase seen"; exit 0; }
echo "$(ts) armed (profiling phase started)"
sleep 300
while ! grep -q "agentx rc=" $L; do
  n=$(ssh -n -o BatchMode=yes $DECODE_SSH "docker logs --since 300s $CTR-decode 2>&1 | grep -c 'Decode batch'")
  f=$(ssh -n -o BatchMode=yes $DECODE_SSH "docker logs --since 90s $CTR-decode 2>&1 | grep -c -E 'HSA_STATUS_ERROR|Memory access fault|Fatal Python error'")
  if [[ "${n:-x}" == 0 || ( -n "$f" && "$f" != 0 ) ]]; then
    echo "$(ts) GUARD: decode batches in 300 s=$n fatal lines=$f -> docker stop $CTR-agentx"
    docker stop -t 30 $CTR-agentx; break
  fi
  sleep 60
done
echo "$(ts) GUARD_DONE"
