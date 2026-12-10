#!/usr/bin/env bash
# calib_window.sh <run dir> <tdir> [conc=320]  (node side; started in the background by go_cru_aklr.sh when CALIB=1)
# Opens ONE calibrated-profiler window per D rank during the scored AgentX phase (DESIGN.md 2.1): fires (touch
# <tdir>/start_window) when the scored phase has run >= AT_MIN (5) minutes and EVERY D DP rank (sglang:num_running_reqs
# {engine_type="decode"} on :6200, 4 series) is in LO-HI (22-34) for 3 polls in a row (10 s apart); from RELAX_MIN (12) scored
# minutes the band is 21-40; from LAST_MIN (18) it is 15-50 (logged; the analyzer bins by per-iteration bs anyway).
# Then waits <= 5 min for "window closed" in 4 calib-<pid>.log files and writes <tdir>/window_wall.txt (fire=, closed= UTC,
# band=) for the analyzer's D-log exclusion. Exits when done, when the D container is gone, or after MAX_H (4) hours.
# v3b (2026-12-09): CALIB_NWIN=N windows (default 1 = v2). Window k >= 2 fires (touch <tdir>/start_window_<k>) once window
# k-1 has closed on 4 ranks, SPACING_S (180) s have passed, and the band rule above holds for 3 polls again. window_wall.txt
# keeps fire=/closed= (window 1, v2 readers) and adds fire_<k>=/closed_<k>=/ranks_closed_<k>= per window and windows_closed=.
# Exit 0 = all N windows closed on 4 ranks; 5 = fewer (>= 1 complete); 3 = none fired; 4 = window 1 not closed on 4 ranks.
# MOE_REC=1 (v3b 12-10): POST D :$D_PORT /start_expert_distribution_record right before window k fires, and /stop_ + /dump_
# after it closed; HTTP codes in window_wall.txt as moe_rec_<k>=start:<code>,stop:<code>,dump:<code> (dump file: D
# /tmp/calib/expert/expert_distribution_recorder_<time>.pt, rank 0, logical counts summed over the recorded passes).
# Never deletes; writes only <tdir>/{start_window*,window_wall.txt} and stdout.
set -u
R=${1:?run dir}; TD=${2:?trace dir}; CONC=${3:-320}
AT=${AT_MIN:-5}; RELAX=${RELAX_MIN:-12}; LAST=${LAST_MIN:-18}; POLL=${POLL_S:-10}; MAXH=${MAX_H:-4}; PORT=${D_PORT:-6200}
T=$(basename "$R"); CL=$R-c$CONC/bench/client.log
ts() { date -u +%FT%TZ; }
scored_min() { tail -c 20000 "$CL" 2>/dev/null | tr '\r' '\n' | grep -aoE "\[realtime [0-9]+:[0-9]+ profiling\]" | tail -1 | grep -oE "[0-9]+:" | tr -d :; }
running() { curl -s -m 5 "localhost:$PORT/metrics" 2>/dev/null | grep -E '^sglang:num_running_reqs\{' | grep 'engine_type="decode"' | awk '{print int($NF)}'; }
NW=${CALIB_NWIN:-1}; SPACING=${SPACING_S:-180}
seen=0; t_end=$(( $(date +%s) + ${MAX_S:-$(( MAXH * 3600 ))} ))   # MAX_S: dry runs only
echo "$(ts) calib_window: run $T tdir $TD windows $NW (spacing ${SPACING}s) at>=$AT min band 22-34 (21-40 from $RELAX, 15-50 from $LAST)"
WW=""; done_k=0; band=strict; v=""
moe() { [ "${MOE_REC:-0}" = 1 ] || { echo off; return; }; curl -s -m 60 -o /dev/null -w '%{http_code}' -X POST "localhost:$PORT/$1_expert_distribution_record" 2>/dev/null || echo err; }
wait_band() {  # wait_band <k>: 3 polls in band (scored >= AT min, 4 D ranks); 0 = fired, 2 = D gone, 3 = timeout
  local n=0 m c lo hi ok x
  while [ "$(date +%s)" -lt "$t_end" ]; do
    if docker ps --format '{{.Names}}' | grep -qx "yihou-dsv41-$T-d0"; then seen=1
    elif [ "$seen" = 1 ]; then echo "$(ts) D container gone before window $1 fired"; return 2; fi
    m=$(scored_min); v=$(running | tr '\n' ' '); c=$(wc -w <<< "$v")
    lo=22; hi=34; band=strict
    if [ -n "$m" ] && [ "$m" -ge "$LAST" ]; then lo=15; hi=50; band=last
    elif [ -n "$m" ] && [ "$m" -ge "$RELAX" ]; then lo=21; hi=40; band=relaxed; fi
    ok=0
    if [ -n "$m" ] && [ "$m" -ge "$AT" ] && [ "$c" = 4 ]; then
      ok=1; for x in $v; do { [ "$x" -lt "$lo" ] || [ "$x" -gt "$hi" ]; } && ok=0; done
    fi
    [ "$ok" = 1 ] && n=$((n + 1)) || n=0
    echo "$(ts) win=$1 scored_min=${m:-NA} d_running=[$v] band=$band($lo-$hi) streak=$n"
    [ "$n" -ge 3 ] && return 0
    sleep "$POLL"
  done
  return 3
}
for k in $(seq 1 "$NW"); do
  if [ "$k" -gt 1 ]; then echo "$(ts) spacing ${SPACING}s before window $k"; sleep "$SPACING"; fi
  wait_band "$k"; r=$?; lastr=$r
  if [ "$r" != 0 ]; then echo "$(ts) window $k did not fire (rc $r)"; break; fi
  ms=$(moe start); F=$(date -u +%FT%TZ); f=start_window; [ "$k" -gt 1 ] && f=start_window_$k
  touch "$TD/$f"; echo "$(ts) $f (band $band, running [$v])"
  nc=0; for i in $(seq 1 $(( ${CLOSE_WAIT_S:-300} / POLL ))); do
    nc=$(grep -l "window closed win=$k \|window closed reason" "$TD"/calib-*.log 2>/dev/null | wc -l); [ "$nc" -ge 4 ] && break; sleep "$POLL"
  done
  [ "$k" -gt 1 ] && nc=$(grep -l "window closed win=$k " "$TD"/calib-*.log 2>/dev/null | wc -l)
  C=$(date -u +%FT%TZ); mt=$(moe stop); md=$(moe dump)
  [ "$k" = 1 ] && WW=$(printf 'fire=%s\nclosed=%s\nband=%s\nrunning_at_fire=%s\nranks_closed=%s\n' "$F" "$C" "$band" "$v" "$nc")
  WW=$(printf '%s\nfire_%s=%s\nclosed_%s=%s\nband_%s=%s\nranks_closed_%s=%s\nmoe_rec_%s=start:%s,stop:%s,dump:%s\n' "$WW" "$k" "$F" "$k" "$C" "$k" "$band" "$k" "$nc" "$k" "$ms" "$mt" "$md")
  printf '%s\nwindows_closed=%s\nwindows_planned=%s\n' "$WW" "$done_k" "$NW" > "$TD/window_wall.txt"
  echo "$(ts) window $k: ranks with closed window: $nc (expect 4)"; grep -h "window closed win=$k \|window closed reason" "$TD"/calib-*.log 2>/dev/null
  [ "$nc" -ge 4 ] || { echo "$(ts) window $k not closed on 4 ranks; no further window"; break; }
  done_k=$k
  printf '%s\nwindows_closed=%s\nwindows_planned=%s\n' "$WW" "$done_k" "$NW" > "$TD/window_wall.txt"
done
[ -z "$WW" ] && { echo "$(ts) no window fired"; [ "${lastr:-3}" = 2 ] && exit 2; exit 3; }   # 2 = D gone (v2 semantics)
[ "$done_k" = 0 ] && exit 4
[ "$done_k" -ge "$NW" ] && exit 0 || exit 5
