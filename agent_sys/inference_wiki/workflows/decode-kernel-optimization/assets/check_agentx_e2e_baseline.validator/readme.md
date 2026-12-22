# check_agentx_e2e_baseline

Judges `agentx_e2e_baseline` (structured_text): Measure the profiler-off C320 baseline, load and repeat evidence.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
json_files:
  items/text.json:
  - image_digest
  - engine_revision
  - layout
  - workload
  - runs
  - headline
  - decode_step_ms
  - isl_osl
  - running_per_rank
  - acceptance
  - replicate_delta_pct
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. A line
floor is set well under a real result. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.
