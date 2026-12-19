# check_calibprof_server_profile

Judges `calibprof_server_profile` (structured_text): Capture calibrated served phases and the top operator families by bin.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
json_files:
  items/text.json:
  - measurements
  - gemm_shapes
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. A line
floor is set well under a real result. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.
