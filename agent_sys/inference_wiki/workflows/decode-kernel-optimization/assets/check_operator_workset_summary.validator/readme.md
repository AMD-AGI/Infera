# check_operator_workset_summary

Judges `operator_workset_summary` (structured_text): Extract Tool 2 and Tool 3 comparisons and candidate operator worksets.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
json_files:
  items/text.json:
  - comparisons
  - exact_rows
  - gemm_shapes
min_matches:
  items/text.json:
    pattern: '"bin_gaps"\s*:\s*\{'
    n: 1
    why: bin_gaps must be an object of gap reasons by bin, {} when coverage is complete
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. A line
floor is set well under a real result. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.

The parity gate checks `bin_gaps` as an object and requires a reason for every incomplete bin. A fully covered workset uses `{}`. The `min_matches` rule requires the object itself, so an omission fails here rather than at parity.
