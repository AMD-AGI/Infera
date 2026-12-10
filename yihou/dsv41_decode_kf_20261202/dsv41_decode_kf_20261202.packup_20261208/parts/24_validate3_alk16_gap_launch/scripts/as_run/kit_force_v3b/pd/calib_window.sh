#!/usr/bin/env bash
# calib_window.sh <run dir> <tdir> [conc=320]  (node side; started in the background by go_cru_aklr.sh when CALIB=1)
# Opens ONE calibrated-profiler window per D rank during the scored AgentX phase (DESIGN.md 2.1): fires (touch
# <tdir>/start_window) when the scored phase has run >= AT_MIN (5) minutes and EVERY D DP rank (sglang:num_running_reqs
# {engine_type="decode"} on :6200, 4 series) is in LO-HI (22-34) for 3 polls in a row (10 s apart); from RELAX_MIN (12) scored
# minutes the band is 21-40; from LAST_MIN (18) it is 15-50 (logged; the analyzer bins by per-iteration bs anyway).
# Then waits <= 5 min for "window closed" in 4 calib-<pid>.log files and writes <tdir>/window_wall.txt (fire=, closed= UTC,
# band=) for the analyzer's D-log exclusion. Exits when done, when the D container is gone, or after MAX_H (4) hours.
# Never deletes; writes only <tdir>/{start_window,window_wall.txt} and stdout.
set -u
R=${1:?run dir}; TD=${2:?trace dir}; CONC=${3:-320}
AT=${AT_MIN:-5}; RELAX=${RELAX_MIN:-12}; LAST=${LAST_MIN:-18}; POLL=${POLL_S:-10}; MAXH=${MAX_H:-4}; PORT=${D_PORT:-6200}
T=$(basename "$R"); CL=$R-c$CONC/bench/client.log
ts() { date -u +%FT%TZ; }
scored_min() { tail -c 20000 "$CL" 2>/dev/null | tr '\r' '\n' | grep -aoE "\[realtime [0-9]+:[0-9]+ profiling\]" | tail -1 | grep -oE "[0-9]+:" | tr -d :; }
running() { curl -s -m 5 "localhost:$PORT/metrics" 2>/dev/null | grep -E '^sglang:num_running_reqs\{' | grep 'engine_type="decode"' | awk '{print int($NF)}'; }
seen=0; n=0; fired=0; t_end=$(( $(date +%s) + ${MAX_S:-$(( MAXH * 3600 ))} ))   # MAX_S: dry runs only
echo "$(ts) calib_window: run $T tdir $TD at>=$AT min band 22-34 (21-40 from $RELAX, 15-50 from $LAST)"
while [ "$(date +%s)" -lt "$t_end" ]; do
  if docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0"; then seen=1
  elif [ "$seen" = 1 ]; then echo "$(ts) D container gone before the window fired"; exit 2; fi
  m=$(scored_min); v=$(running | tr '\n' ' '); c=$(wc -w <<< "$v")
  lo=22; hi=34; band=strict
  if [ -n "$m" ] && [ "$m" -ge "$LAST" ]; then lo=15; hi=50; band=last
  elif [ -n "$m" ] && [ "$m" -ge "$RELAX" ]; then lo=21; hi=40; band=relaxed; fi
  ok=0
  if [ -n "$m" ] && [ "$m" -ge "$AT" ] && [ "$c" = 4 ]; then
    ok=1; for x in $v; do { [ "$x" -lt "$lo" ] || [ "$x" -gt "$hi" ]; } && ok=0; done
  fi
  [ "$ok" = 1 ] && n=$((n + 1)) || n=0
  echo "$(ts) scored_min=${m:-NA} d_running=[$v] band=$band($lo-$hi) streak=$n"
  if [ "$n" -ge 3 ]; then
    F=$(date -u +%FT%TZ); touch "$TD/start_window"; fired=1; echo "$(ts) start_window (band $band, running [$v])"; break
  fi
  sleep "$POLL"
done
[ "$fired" = 1 ] || { echo "$(ts) no window fired"; exit 3; }
for i in $(seq 1 $(( 300 / POLL ))); do
  nc=$(grep -l "window closed" "$TD"/calib-*.log 2>/dev/null | wc -l); [ "$nc" -ge 4 ] && break; sleep "$POLL"
done
C=$(date -u +%FT%TZ)
printf 'fire=%s\nclosed=%s\nband=%s\nrunning_at_fire=%s\nranks_closed=%s\n' "$F" "$C" "$band" "$v" "$nc" > "$TD/window_wall.txt"
echo "$(ts) ranks with closed window: $nc (expect 4)"; grep -h "window closed" "$TD"/calib-*.log 2>/dev/null
[ "$nc" -ge 4 ] && exit 0 || exit 4
