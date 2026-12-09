#!/usr/bin/env bash
# calib_finalize.sh <run dir> <tag>  (node side; PD_BEFORE_STOP of s3_pd_2p1d4_8g.sh: after the last point, engines still up)
# If a window fired (CALIB_TDIR/start_window): touch finalize, wait <= FIN_MIN (10) min until every rank that closed a window
# has written finalized-<pid> (json-tool trace-<pid>.json), then record sizes + sha256 (<run dir>/calib/SHA256SUMS) and copy the
# small files (steps-*.json, calib-*.log, window_wall.txt, SHA256SUMS, sizes) to <run dir>/calib/ on NFS. Traces stay
# node-local in CALIB_TDIR (= $SGL_LOCAL_ROOT/<tag>/d0/tmp/calib). Always exits 0 (the chain must stop the engines).
set -u
RUN=${1:?run}; TAG=${2:?tag}; TD=${CALIB_TDIR:?}; FIN=${FIN_MIN:-10}
ts() { date -u +%FT%TZ; }
O=$RUN/calib; mkdir -p "$O"
echo "$(ts) calib_finalize: $TAG tdir $TD"
if [ ! -e "$TD/start_window" ]; then echo "$(ts) calib_finalize: no window fired; nothing to finalize" | tee "$O/NO_WINDOW"; exit 0; fi
touch "$TD/finalize"; t0=$(date +%s)
while :; do
  nw=0; nf=0
  for f in $(grep -l "window closed" "$TD"/calib-*.log 2>/dev/null); do p=${f##*/calib-}; p=${p%.log}; nw=$((nw + 1)); [ -e "$TD/finalized-$p" ] && nf=$((nf + 1)); done
  [ "$nw" -gt 0 ] && [ "$nf" -ge "$nw" ] && break
  [ $(( $(date +%s) - t0 )) -ge $(( FIN * 60 )) ] && { echo "$(ts) calib_finalize: timeout, $nf of $nw window ranks finalized"; break; }
  sleep 10
done
echo "$(ts) calib_finalize: finalized $nf of $nw window ranks in $(( $(date +%s) - t0 )) s"
ls -la "$TD" > "$O/ls.txt" 2>&1
(cd "$TD" && sha256sum trace-*.json steps-*.json) > "$O/SHA256SUMS" 2>/dev/null
cp -p "$TD"/steps-*.json "$TD"/calib-*.log "$TD"/window_wall.txt "$O/" 2>/dev/null
echo "$TD" > "$O/TRACE_DIR.txt"; echo "finalized=$nf windows=$nw seconds=$(( $(date +%s) - t0 ))" > "$O/FINALIZE.txt"
exit 0
