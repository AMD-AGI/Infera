#!/bin/bash
# aklr_check.sh <run_dir> <router_port>: three short reasoning chats through the router (outputs kept) + the AKLR lines of
# every engine log so far (aklr_trace_<role>.txt). Read-only on the engines.
R=$1; P=$2
for i in 1 2 3; do
  case $i in 1) q="What is 17 * 23? Answer with the number.";; 2) q="Name the capital of France and one famous museum there.";; 3) q="Write a Python function that returns the n-th Fibonacci number.";; esac
  curl -s -m 900 http://127.0.0.1:$P/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"deepseek-ai/DeepSeek-V4.1-Flash\",\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}],\"max_tokens\":512}" > "$R/aklr_chat$i.json"
  echo "$(date -u +%FT%TZ) aklr_check chat$i: $(head -c 400 "$R/aklr_chat$i.json")"
done
for r in p0 p1 d0; do grep -a -iE "aklr" "$R/$r/server.log" > "$R/aklr_trace_$r.txt" 2>/dev/null; echo "$(date -u +%FT%TZ) aklr_check $r: $(wc -l < "$R/aklr_trace_$r.txt") aklr lines"; done
