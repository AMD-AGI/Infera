# Derive the load and workset shape ranges

Use the canonical Wiki Tasks `trace-analysis` and `queue-residence` for client cohorts, rank-local occupancy and measured context support. Retain the native output that downstream leaves consume.

Read `AGENT_SYS_INPUT_AGENTX_E2E_BASELINE`. Recompute the D running histogram by time window and rank, the client ISL/OSL percentiles and time-weighted context length during D. Keep client-phase wall-time, per-request distributions and D log lines as separate denominators. Record chosen steady bounds and the evidence that supports them. Replay the same input records before publishing.

Read graph bucket rounding and rank padding from the pinned engine source. For DSPARK block 5 record six VERIFY and five draft rows per rank-local batch element. Measure whether feed-forward and collective shapes use rank-max padding, and state where TP, attention DP and EP appear. Keep requests above the ISL or OSL cap on the original route. Distinguish ISL P90 from evolving context L, and keep length-dependent indexer/attention cases.

Publish `AGENT_SYS_OUTPUT_DECODE_LOAD_SHAPES` with `items/text.json` fields `bins` (records with `id`, `min_running`, `max_running`), `graph_buckets`, `verify_tokens`, `attention_dp_ranks`, `isl_cap`, `osl_cap` and `source`. Include descriptive steady occupancy, context and draft rows as additional fields. Attach the time-aligned extracts or their scoped provenance and the calculation.

Attach `items/result/summary.json`, `workset_params.json`, `inputs/client_requests.csv.gz` and `inputs/d_decode_lines.log.gz` below `items/result/`, using the established load-shapes extractor. The trustworthiness check recomputes caps, steady shares, captured graph buckets and VERIFY/draft rows. Include `draft_tokens` in the downstream record.


Use the retained `load_shapes.py` from Knowledge PR #22 to regenerate the
source-stage measurements on CPU. Write the extracts and analysis in the
task's assigned output directory.

```sh
result="$AGENT_SYS_OUTPUT_DECODE_LOAD_SHAPES/items/result"
tool="$AGENT_SYS_TASK_PACKAGE/assets/derive_decode_load_shapes.task/load_shapes.py"
python3 "$tool" extract --dlog "$D_LOG" --client "$CLIENT_EXPORT" --out "$result/inputs"
python3 "$tool" analyze --dlog "$result/inputs/d_decode_lines.log.gz" \
  --client "$result/inputs/client_requests.csv.gz" --out "$result" \
  --steady-from-s "$STEADY_FROM" --steady-to-s "$STEADY_TO"
cp "$result/analysis.json" "$result/summary.json"
```

Check `running_windows.csv` to choose the final steady window, then rerun
the analysis and refresh `summary.json`. Keep `workset_params.json` and give
each running bin a distinct, nonempty string ID. Keep authorized raw inputs and private
identifiers outside shared artifacts.

Retain actual DP rank labels on every Decode-batch line in the extracted D log. Derive `attention_dp_ranks` from the complete contiguous observed rank population and reconcile it with the resolved baseline placement. Missing rank labels or incomplete coverage block the native gate and must be reported/recollected. The profiling input gate cross-checks both verified records.
