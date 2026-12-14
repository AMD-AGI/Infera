# check_calibprof_server_profile

Judges `calibprof_server_profile` (reproducible): A calibrated-profiler window of a live SGLang server - gate summary, per-rank per-phase per-kernel table, smoke verdicts, step labels, trace hashes - with the kit and the command that reproduce it.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
require_items:
- result
- env
- command
- kit
require_files:
- items/result/table.json
- items/result/table.md
- items/result/smoke/validate-window.json
- items/result/steps/steps-*.json
- items/result/traces.sha256
- items/result/driver.log
- items/env/environment.md
json_files:
  items/result/summary.json:
  - config
  - expected_ranks
  - ranks
  - rank_pids
  - min_verify_steps
  - causality_violations_total
  - worst_unattributed_or_other_frac
  - smoke_window_pass
  - per_rank
  items/result/table.json: []
numeric:
- file: items/result/summary.json
  key: ranks
  min: 1
  why: at least one server rank; the full rank set is check_calibprof_evidence
- file: items/result/summary.json
  key: causality_violations_total
  max: 0
  why: a GPU start before its launch call means the timestamps are not trustworthy
    (RUNPLAN S3)
- file: items/result/summary.json
  key: worst_unattributed_or_other_frac
  max: 0.05
  why: 'RUNPLAN S3: above 5% of VERIFY kernel time unassigned the per-phase table
    is provisional'
- file: items/result/summary.json
  key: smoke_window_pass
  min: 1
  why: 'RUNPLAN S1: without a window-mode smoke PASS the phase rule is unproven'
executable:
- items/command
shell_parses:
- items/command
min_lines:
  README.md: 15
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. A line
floor is set well under a real result. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.

## Calibration

Measured on the 2026-11-13 v3-180 run: ranks 4, min_verify_steps 20, causality 0, worst share 0.017
(other 12 ms of ~729 ms VERIFY kernel time per rank, 0 unattributed), smoke_window_pass 1 -> PASS.
The bounds come from RUNPLAN's stop conditions written before the run (S1, S3), not from this result;
min_verify_steps is a floor (half the configured steps). README floor 15 lines is ~1/3 of the real one.
Review of PR dorado269/infera_knowledge#8 (2026-11-13): the summary-only gate passed a result with no table,
a 1-rank table, and a count-based unattributed share; now (a) the evidence files are required, (b)
check_calibprof_evidence derives the rank count from the config and recomputes the duration-based share
from table.json, (c) min steps is the configured CALIB_STEPS, not a floor.
Bucket ms/step values are deliberately not bounded: they depend on batch size, node and request mix.
Controls 2026-11-13: real handoffs (window v180p1 and capture v180p3) calibprof_server_profile.packup_20261113 PASS; astk template skeleton FAIL
(placeholder README, seal refused); empty dir FAIL; same handoff with causality 3 and min_verify_steps 4 FAIL
on exactly those two bounds.
