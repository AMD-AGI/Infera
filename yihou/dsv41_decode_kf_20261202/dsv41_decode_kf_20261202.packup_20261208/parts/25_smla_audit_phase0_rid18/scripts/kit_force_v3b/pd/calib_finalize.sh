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
# v3b (12-10): post-bench text sample through the router (engines still up): fixed prompts, temperature 0, 200 tokens;
# raw replies to <run>/calib/text_sample.jsonl (garbage check per arm; aklr_check.sh's pre-bench aklr_chat*.json stay)
if [ "${TEXT_SAMPLE:-1}" = 1 ]; then
  for q in "What is 17*23? Answer with the number only." "Write one sentence about the moon." \
           "List the first five prime numbers, comma separated." "Translate to French: The weather is nice today."; do
    body=$(printf '{"model":"%s","messages":[{"role":"user","content":"%s"}],"temperature":0,"max_tokens":200}' "${SERVED:-deepseek-ai/DeepSeek-V4.1-Flash}" "$q")
    r=$(curl -s -m 120 -H 'Content-Type: application/json' -d "$body" "localhost:${PD_RT_PORT:-8000}/v1/chat/completions" 2>&1 | tr '\n' ' ')
    [ "${r:0:1}" = "{" ] || r="\"$(tr -d '"\\' <<< "$r")\""   # non-JSON reply (curl error ...) -> JSON string
    printf '{"prompt": "%s", "reply": %s}\n' "$q" "$r" >> "$O/text_sample.jsonl"
  done
  echo "$(ts) calib_finalize: text sample -> $O/text_sample.jsonl ($(wc -l < "$O/text_sample.jsonl") lines)"
fi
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
if [ "${TRACE_SYNC:-1}" = 1 ]; then   # v3b (12-10): ALL raw traces to NFS (<run>/calib/traces/, checked against SHA256SUMS)
  mkdir -p "$O/traces"; t1=$(date +%s); cp -p "$TD"/trace-*.json "$O/traces/" 2>/dev/null
  (cd "$O/traces" && sha256sum -c --quiet ../SHA256SUMS --ignore-missing) && echo "traces_synced=ok bytes=$(du -sb "$O/traces" | cut -f1) seconds=$(( $(date +%s) - t1 ))" > "$O/TRACES.txt" \
    || echo "traces_synced=sha256_mismatch" > "$O/TRACES.txt"
  echo "$(ts) calib_finalize: $(cat "$O/TRACES.txt")"
fi
if ls "$TD"/expert/*.pt > /dev/null 2>&1; then mkdir -p "$O/expert"; cp -p "$TD"/expert/*.pt "$O/expert/"; (cd "$TD/expert" && sha256sum *.pt) > "$O/expert/SHA256SUMS"; fi
echo "$TD" > "$O/TRACE_DIR.txt"; echo "finalized=$nf windows=$nw seconds=$(( $(date +%s) - t0 ))" > "$O/FINALIZE.txt"
exit 0
