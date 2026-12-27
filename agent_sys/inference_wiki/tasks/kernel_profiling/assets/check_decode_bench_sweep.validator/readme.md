# check_decode_bench_sweep

Judges `decode_bench_sweep` (reproducible): An ISL/batch/layout sweep with the decode bench: question, design (shuffled order, gates), results table, conclusion, caveats.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
json_files:
  items/result/summary.json:
  - status
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. This
package sets no line floor. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.

## Calibration

Deliberately LIGHT (user 10-29): a parseable summary.json with a status, no secrets; agent_sys adds README sections and result/env items.
