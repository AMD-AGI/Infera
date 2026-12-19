# Derive the load and workset shape ranges

Use the canonical Wiki Tasks `trace-analysis` and `queue-residence` for client cohorts, rank-local occupancy and measured context support. Retain the native output that downstream leaves consume.

Read `AGENT_SYS_INPUT_AGENTX_E2E_BASELINE`. Recompute the D running histogram by time window and rank, the client ISL/OSL percentiles and time-weighted context length during D. Keep client-phase wall-time, per-request distributions and D log lines as separate denominators. Record chosen steady bounds and the evidence that supports them. Replay the same input records before publishing.

Read graph bucket rounding and rank padding from the pinned engine source. For DSPARK block 5 record six VERIFY and five draft rows per rank-local batch element. Measure whether feed-forward and collective shapes use rank-max padding, and state where TP, attention DP and EP appear. Keep requests above the ISL or OSL cap on the original route. Distinguish ISL P90 from evolving context L, and keep length-dependent indexer/attention cases.

Publish `AGENT_SYS_OUTPUT_DECODE_LOAD_SHAPES` with `items/text.json` fields `bins` (records with `id`, `min_running`, `max_running`), `graph_buckets`, `verify_tokens`, `attention_dp_ranks`, `isl_cap`, `osl_cap` and `source`. Include descriptive steady occupancy, context and draft rows as additional fields. Attach the time-aligned extracts or their scoped provenance and the calculation.
