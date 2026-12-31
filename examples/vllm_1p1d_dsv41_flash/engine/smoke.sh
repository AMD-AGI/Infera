#!/usr/bin/env bash
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# what: service check PLUS positive evidence that each feature of this deployment took effect.
# why : a green /health proves the processes are alive — not that P and D paired, that KV moved
#       over RDMA, that both legs run DP2 with fp8 KV, that UMBP is wired, or that DSpark drafts.
#       Every check below reads a signal that goes RED when its feature is silently absent.
# how : bash cluster/<your-cluster>.sh smoke    (exit 1 if any hard check fails)
set -uo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$DIR/../common.sh"
require_env PREFILL_NODE; require_env PREFILL_IP; require_env DECODE_NODE; require_env DECODE_IP
URL="http://$PREFILL_IP:$ROUTER_PORT"
PLOG="$LOG_DIR/prefill.log" DLOG="$LOG_DIR/decode.log"
bad=0
check(){ if [ "$2" = ok ]; then echo -e "  ${GRN}ok${NC}   $1"; else echo -e "  ${RED}FAIL${NC} $1"; bad=1; fi; }
count(){ grep -ac -- "$2" "$1" 2>/dev/null || true; }
chat(){  # chat PROMPT MAX_TOKENS [STREAM] -> response body on stdout
  python3 -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": sys.argv[2]}],
    "max_tokens": int(sys.argv[3]), "stream": sys.argv[4] == "1"}))' "$SERVED" "$1" "$2" "${3:-0}" \
  | curl -s -m 900 "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d @-
}
# RDMA bytes sent by every NIC on the prefill node. ionic exposes hw_counters/tx_rdma_ucast_bytes
# (bytes) and no standard port_xmit_data (4-byte words); take whichever exists.
nic_tx(){ on "$PREFILL_NODE" 'for p in /sys/class/infiniband/*/ports/1; do
  if [ -r $p/hw_counters/tx_rdma_ucast_bytes ]; then cat $p/hw_counters/tx_rdma_ucast_bytes
  elif [ -r $p/counters/port_xmit_data ]; then echo $(( $(cat $p/counters/port_xmit_data) * 4 )); fi
done | awk "{s+=\$1} END {print s+0}"'; }
# Processes of a leg (by its HIP_VISIBLE_DEVICES) that map the GEM allocator.
gem_procs(){ on "$1" "docker exec $CTR bash -c 'n=0; for e in /proc/[0-9]*/environ; do p=\${e%/environ}
  { tr \"\\\\0\" \"\\\\n\" < \$e; } 2>/dev/null | grep -qx \"HIP_VISIBLE_DEVICES=$2\" || continue
  grep -q libhip_gem_alloc \$p/maps 2>/dev/null && n=\$((n + 1)); done; echo \$n'"; }
# The decode leg's DSpark counters as "drafts accepted-tokens series", off its own /metrics (from inside the node's
# container, as wait_leg reaches a leg). vLLM exports one series per DP rank (label engine); they are summed.
spec_ctr(){ on "$DECODE_NODE" "docker exec $CTR curl -sf -m10 http://$DECODE_IP:$DECODE_PORT/metrics" | awk '
  {split($1, m, "{")} m[1] == "vllm:spec_decode_num_drafts_total" {d += $NF; n++}
  m[1] == "vllm:spec_decode_num_accepted_tokens_total" {a += $NF} END {printf "%.0f %.0f %d\n", d, a, n}'; }
# Matches in router.log, which colours its field names (worker=...): stripped first.
rcount(){ sed 's/\x1b\[[0-9;]*m//g' "$LOG_DIR/router.log" 2>/dev/null | grep -acF -- "$1"; }

echo "===== 1. router + PD pairing ====="
# One prefill and one decode worker, each with its DP ranks. A single worker means the second leg
# never registered in etcd — which a per-leg /health check cannot tell you.
w=$(curl -s -m10 "$URL/v1/workers")
echo "$w" | python3 -c 'import json,sys
for x in json.load(sys.stdin).get("workers", []):
    print("  ", x.get("disagg_mode"), x.get("url"), "dp_size=%s" % x.get("dp_size"), "kv_events=%s" % bool(x.get("kv_events_endpoint")))' 2>/dev/null
np=$(echo "$w" | grep -o '"disagg_mode": *"prefill"' | wc -l); nd=$(echo "$w" | grep -o '"disagg_mode": *"decode"' | wc -l)
check "router sees $np prefill + $nd decode worker(s) (want 1 + 1)" "$([ "$np" -ge 1 ] && [ "$nd" -ge 1 ] && echo ok)"
sd0=$(spec_ctr)  # before this script's own requests; block 5 compares

echo; echo "===== 2. completions through the router ====="
# max_tokens 512 on purpose: DeepSeek-V4.1 thinks first and the reasoning is billed against the
# same budget; at a small value content comes back empty with finish_reason=length.
r=$(chat "What is the capital of France? Answer in one short sentence." 512)
echo "$r" | python3 -c 'import json,sys
d=json.load(sys.stdin); c=d["choices"][0]; m=c["message"]; u=d.get("usage", {})
print("   content  :", (m.get("content") or "").strip()[:120])
print("   reasoning:", (m.get("reasoning_content") or m.get("reasoning") or "")[:80].replace("\n", " "), "...")
print("   finish   :", c.get("finish_reason"), "| usage", u.get("prompt_tokens"), "prompt /", u.get("completion_tokens"), "completion")' 2>/dev/null \
  || echo "   raw: ${r:0:300}"
check "non-streaming answer names Paris" "$(echo "$r" | grep -q Paris && echo ok)"
s=$(chat "Count from 1 to 20, separated by commas." 512 1)
ev=$(echo "$s" | grep -c '^data: {'); done_=$(echo "$s" | grep -c '^data: \[DONE\]')
check "streaming: $ev SSE chunks, [DONE]=$done_" "$([ "$ev" -gt 5 ] && [ "$done_" = 1 ] && echo ok)"

echo; echo "===== 3. KV moves over RDMA ====="
# A ~16k-token prompt forces a real KV transfer; the NIC byte counters must move with it. With
# MC_DISABLE_HIP=1 Mooncake has no HIP-IPC shortcut even when both legs share a node, so a flat
# counter means the KV took another path (TCP) — that path WORKS, it is just 5-20x slower.
tx0=$(nic_tx)
long=$(python3 -c 'import random; r=random.Random(7); w="river mountain window garden lantern bridge tower valley ocean island".split(); print(" ".join(r.choice(w) for _ in range(12000)) + " ... How many words were there, roughly? One number.")')
chat "$long" 64 >/dev/null
tx1=$(nic_tx)
mb=$(( (tx1 - tx0) / 1000000 ))
check "RDMA NICs on the prefill node sent ${mb} MB during one 16k-token request" "$([ "$mb" -gt 10 ] && echo ok)"
for f in "$PLOG" "$DLOG"; do
  printf '   %-8s HCAs=%s  tcp-fallback=%s  handshake-errors=%s\n' "$(basename "$f" .log)" \
    "$(grep -aoE 'Found [0-9]+ HCAs?' "$f" | head -1 | grep -oE '[0-9]+')" \
    "$(count "$f" 'MC_FORCE_TCP\|falling back to TCP\|Fallback to TCP')" "$(count "$f" 'handshake.*fail\|GID is NULL')"
done
n_to=$(count "$DLOG" "Timeout waiting for P side ready")
check "decode never timed out waiting for a prefill send ($n_to)" "$([ "$n_to" = 0 ] && echo ok)"

echo; echo "===== 4. resolved engine settings (read back from the engines' own logs) ====="
for f in "$PLOG" "$DLOG"; do
  leg=$(basename "$f" .log)
  dp=$(grep -aoE "data_parallel_size[=:] ?[0-9]+" "$f" | head -1 | grep -oE '[0-9]+$')
  kvd=$(grep -aoE "kv_cache_dtype[=:] ?'?[a-z0-9_]+" "$f" | head -1 | grep -oE "[a-z0-9_]+$")
  kvc=$(grep -aoE 'GPU KV cache size: [0-9,]+ tokens' "$f" | head -1 | grep -oE '[0-9,]+')
  echo "   $leg: dp=${dp:-?} kv_cache_dtype=${kvd:-?} KV cache/rank=${kvc:-?} tokens"
  check "$leg runs DP2 with fp8_e4m3 KV" "$([ "${dp:-}" = 2 ] && [ "${kvd:-}" = fp8_e4m3 ] && echo ok)"
done
# The connector's "allocated from amdgpu GEM BOs" line is not printed from vLLM's worker processes,
# so read the evidence off the processes: a GEM leg's workers map libhip_gem_alloc.so.
for pair in "prefill:$PREFILL_NODE:${PREFILL_GPUS:-}:${PREFILL_MR_MODE:-${MR_MODE:-}}" \
            "decode:$DECODE_NODE:${DECODE_GPUS:-}:${DECODE_MR_MODE:-${MR_MODE:-}}"; do
  IFS=: read -r leg node gpus mode <<<"$pair"
  g=$(gem_procs "$node" "$gpus" | tr -d '\r\n')
  if [ "$mode" = gem ]; then check "$leg: KV cache in GEM BOs ($g processes map the allocator)" "$([ "${g:-0}" -ge 1 ] && echo ok)"
  else check "$leg: KV cache in KFD memory, MR mode $mode ($g processes map the GEM allocator, want 0)" "$([ "${g:-1}" = 0 ] && echo ok)"; fi
done
if [ "${UMBP:-1}" = "1" ]; then
  u=$(grep -aciE 'UMBPStoreConnector|umbp' "$PLOG")
  check "prefill wired to UMBP ($u log lines; server log: $(grep -ac 'StandaloneServer' "$LOG_DIR/umbp.log" 2>/dev/null))" "$([ "$u" -ge 1 ] && echo ok)"
fi

echo; echo "===== 5. DSpark on decode ====="
# Block (real) verification: a healthy mean acceptance on chat traffic is ~2.5-3.8 of 6. Synthetic
# (golden) mode reports the configured value instead — that is expected, not a measurement. vLLM logs
# that line only periodically, so it is shown, not checked. Checked: the engine logged the rejection
# method the leg was launched with (leg.sh records spec= in decode.cmd; golden.sh relaunches the leg),
# and its counters moved during this script's requests: drafts in both modes, accepted tokens in block.
grep -aoE 'Mean acceptance length: [0-9.]+' "$DLOG" | tail -3 | sed 's/^/   /'
grep -aoE "'rejection_sample_method': '[a-z]+'|synthetic_acceptance_length[^,}]*" "$DLOG" | head -2 | sed 's/^/   /'
spec=$(head -1 "$LOG_DIR/decode.cmd" 2>/dev/null | grep -oE 'spec=[a-z]+' | cut -d= -f2); spec=${spec:-${SPEC_MODE:-block}}
want=block; [ "$spec" = golden ] && want=synthetic
check "decode (launched spec=$spec) logged rejection_sample_method '$want'" \
  "$(grep -aq "'rejection_sample_method': '$want'" "$DLOG" && echo ok)"
read -r d0 a0 _ <<<"$sd0"; read -r d1 a1 n1 <<<"$(spec_ctr)"
check "decode drafted during these requests (+$((d1 - d0)) drafts, $n1 DP series)" "$([ "$d1" -gt "$d0" ] && echo ok)"
if [ "$want" = block ]; then
  check "block verification accepted draft tokens (+$((a1 - a0)))" "$([ "$a1" -gt "$a0" ] && echo ok)"
fi

echo; echo "===== 6. kv-aware routing inputs ====="
# kv-aware steers a prompt by its block hashes only with the router's tokenizer loaded, a KV-event subscription
# to each prefill worker, and a render the router's probe verified against that worker: a DeepSeek-V4.1 prompt
# is hashed only when every candidate's verdict is "verified" (rust/router/src/policy.rs). Without any of the
# three the router routes on load alone, and every check above stays green. Decode's verdict is not checked:
# decode keeps no prefix cache (no KV events), so the verdict does not change which decode rank the router picks.
# The tokenizer and the subscriptions are read off the router's info-level log lines (the default RUST_LOG); the
# verdict off its infera_router_render_parity gauge, which holds the current one (a leg restarted under the same
# router is probed again).
rp=$(curl -sf -m10 "$URL/metrics" 2>/dev/null | grep -a '^infera_router_render_parity{')
r_tok=$(rcount 'kv-aware: loaded tokenizer')
check "router loaded its tokenizer ($r_tok)" "$([ "$r_tok" -ge 1 ] && echo ok)"
pids=$(echo "$w" | python3 -c 'import json,sys
print(*[x.get("worker_id", "") for x in json.load(sys.stdin).get("workers", []) if x.get("disagg_mode") == "prefill"])' 2>/dev/null)
check "router lists the prefill worker ids (${pids:-none})" "$([ -n "$pids" ] && echo ok)"
for id in $pids; do
  check "router subscribed to prefill $id's KV events" "$([ "$(rcount "kv events: subscribing worker=$id ")" -ge 1 ] && echo ok)"
  v=$(grep -aF "worker_id=\"$id\"" <<<"$rp" | awk '{print $NF}' | head -1)
  check "router's render probe verified prefill $id (render_parity ${v:-absent}, want 1)" "$([ "${v:-}" = 1 ] && echo ok)"
done

echo
[ "$bad" = 0 ] && log "smoke PASSED" || { warn "smoke FAILED — read the blocks above"; exit 1; }
