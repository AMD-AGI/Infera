# check_decode_bench_tool

Judges `decode_bench_tool` (code): A decode bench/profiling tool adapted to one model: code (or repo@commit pointer + patches), how to run it, what it measures and does not, and the equivalence evidence against the real server.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. Here it
only scans for template text and secret values (no line floor, no required
items or keys). If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.

## Calibration

Deliberately LIGHT (user 10-29): agent_sys requires README sections Purpose, Interface, Boundary and items/codes; nothing else is gated. Equivalence evidence is expected in the README, not enforced.
