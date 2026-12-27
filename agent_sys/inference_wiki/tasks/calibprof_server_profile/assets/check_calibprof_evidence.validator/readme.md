# check_calibprof_evidence

The table and summary identify a distinct process per supported physical
TP × DP worker at PP=1. Within each measured process, the closed-window steps
file matches the PID and available TP label, and one trace SHA-256 entry is
required. Counts and durations agree with the recorded in-window events.
When all TP labels are absent in legacy evidence, the check establishes
distinct process coverage. The duration-based unassigned share, causality,
missing-symbol counts and steps pass the gates and agree with summary.json.
The summary must be nonprovisional.

Hand-written; see check.py. Judges `calibprof_server_profile`.

## Calibration

Every bound is stated in the docstring in advance (RUNPLAN S1/S3 + the task bar). 2026-11-13 real handoff:
4 of 4 ranks, worst share 0.0169, causality 0, 20 of 20 steps -> PASS. Negatives from the PR review
(summary-only result, 1-rank table, one 100 ms unattributed dispatch) must FAIL.
