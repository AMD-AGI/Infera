#!/usr/bin/env bash
# Read-only look at the two dsweep servers on this node: container state, last log lines, connector API of the running code.
for s in 1 2; do
  n=lyl-dsv41-ds-$s
  docker ps -a -f name=^$n$ --format '{{.Names}} {{.Image}} {{.Status}}' | cut -c1-140
  docker ps -q -f name=^$n$ | grep -q . || continue
  docker exec $n bash -c 'd=$(python3 -c "import importlib.util as u; print(u.find_spec(\"vllm\").submodule_search_locations[0])" 2>/dev/null); echo "vllm at $d"
    grep -nE "class KVCacheAccess|REGISTERS = " $d/config/kv_transfer.py; grep -nE "serving_transient_gib:|enabled: *bool" $d/config/kernel.py
    grep -nE "class DecodeBenchConnector" $d/distributed/kv_transfer/kv_connector/v1/decode_bench_connector.py
    grep -nE "def (kv_cache_access|only_restores_canonical_kv)" $d/distributed/kv_transfer/kv_connector/v1/base.py' 2>&1 | cut -c1-170
  docker logs --tail 400 $n 2>&1 | tr '\r' '\n' | grep -aE 'Error|error|Loading|Capturing|KV cache|extensible|serving transient|ready|Warm' | tail -4 | cut -c1-230
done
