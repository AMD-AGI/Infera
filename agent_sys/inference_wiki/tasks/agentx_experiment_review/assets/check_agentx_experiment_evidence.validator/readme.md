# check_agentx_experiment_evidence

Judges `agentx_experiment_evidence` (reproducible): A dated experiment with deployment layout, sources, arithmetic, reason and decision feedback.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
require_items:
- result
- env
- command
require_files:
- items/result/summary.json
- items/env/environment.md
- items/code/check.py
- items/code/summary.schema.json
json_files:
  items/result/summary.json:
  - status
  - headline
  - runs
  - comparisons
  - sources
executable:
- items/command
shell_parses:
- items/command
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. A line
floor is set well under a real result. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.

## Calibration

Positive historical experiment bundles pass. Empty, template, invented delta, out-of-regime matched arm and missing source controls must fail. Structural checks place no lower bound on throughput or optimization gain.
