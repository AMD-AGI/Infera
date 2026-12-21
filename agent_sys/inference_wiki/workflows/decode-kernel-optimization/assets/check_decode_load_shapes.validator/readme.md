# check_decode_load_shapes

Judges `decode_load_shapes` (structured_text): Derive rank-local bins, graph rows and workload length caps.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
json_files:
  items/text.json:
  - bins
  - graph_buckets
  - verify_tokens
  - attention_dp_ranks
  - isl_cap
  - osl_cap
  - source
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. A line
floor is set well under a real result. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.
