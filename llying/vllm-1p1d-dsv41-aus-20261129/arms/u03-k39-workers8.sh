# u03 (12-05, AUS) = u01 + UMBP transfer pool num_workers 4 -> 8 (config only). Loads and stores share one pool per
# prefill worker (vllm-src-9c1d45c2 .../umbp/runtime/embedded.py:336, standalone.py:542 `num_workers`, default 4,
# validated as a positive int at standalone.py:147-153); more threads let a load start while stores are in flight.
# UMBP_EXTRA_JSON is appended inside the UMBP connector's kv_connector_extra_config (kit engine/leg.sh:132), the same
# dict the standalone runtime reads its options from (runtime/factory.py from_vllm). Check: load q_ms in
# "[umbp_xfer_timing]" vs u01, kv_fetch in_progress W, umbp.log / prefill.log "no reply within 1s" count.
source /perf_apps/liyingli/bench_agentx/dsv41-opt-20261129/w/arms/u01-k39-xfertiming.sh
UMBP_EXTRA_JSON="${UMBP_EXTRA_JSON:+$UMBP_EXTRA_JSON,}\"num_workers\":${UMBP_NUM_WORKERS:-8}"
