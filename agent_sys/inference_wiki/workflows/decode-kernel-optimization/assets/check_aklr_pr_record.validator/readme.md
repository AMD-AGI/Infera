# check_aklr_pr_record

Judges `aklr_pr_record` (structured_text): Record native AKLR workloads, route eligibility and contribution evidence.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
json_files:
  items/text.json:
  - status
  - contributions
  - route_evidence
  - source
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. A line
floor is set well under a real result. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.

The source-specific validator requires the unresolved list, including an empty list for a fully qualified result.
