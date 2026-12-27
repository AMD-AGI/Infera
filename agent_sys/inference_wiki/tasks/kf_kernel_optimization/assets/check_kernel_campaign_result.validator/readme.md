# check_kernel_campaign_result

Judges `kernel_campaign_result` (reproducible): A Hyperloom Kernel Forge campaign result: workset used, iterations, best kernel (patch), correctness and microbench evidence, integration route, e2e A/B, and the lessons.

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
what any correct result satisfies — never wording or an exact number. A line
floor is set well under a real result. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.

## Calibration

Deliberately LIGHT (user 10-29): a parseable summary.json with a status, no secrets.
