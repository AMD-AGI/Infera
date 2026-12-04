#!/bin/bash
# Kill python children of rocprofv3 older than 15 min in each yihou campaign container (Forge preflight probe hang:
# `timeout 90 rocprofv3 ... -- python -c ...` - timeout signals rocprofv3, its python child survives in futex_wait).
# Kills that PID only; prints one REAPED line per kill and appends it to NFS reap.log. Deletes nothing.
LOG=/shared_nfs/yihou/dsv41_decode_kf/forge_status_consolidated/reap_rocprof.log
for c in $(docker ps --format '{{.Names}}' | grep -E "${CTR_RE:-^yihou-dsv41kf-c-}"); do
  docker exec "$c" bash -c '
    for p in $(ps -eo pid=); do
      [ -r /proc/$p/stat ] || continue
      pp=$(awk "{print \$4}" /proc/$p/stat 2>/dev/null); [ -n "$pp" ] || continue
      case "$(cat /proc/$pp/comm 2>/dev/null)" in rocprofv3*) ;; *) continue ;; esac
      case "$(cat /proc/$p/comm 2>/dev/null)" in python*) ;; *) continue ;; esac
      et=$(ps -o etimes= -p $p | tr -d " "); [ "${et:-0}" -gt '"${THRESH:-900}"' ] || continue
      echo "pid=$p ppid=$pp age=${et}s cmd=$(tr "\0" " " < /proc/$p/cmdline | cut -c1-120)"; kill -9 $p
    done' 2>/dev/null | while read -r l; do echo "$(date -u +%FT%TZ) REAPED $c $l" | tee -a "$LOG"; done
done
