# check_operator_workset

Judges `operator_workset` (code): An operator workset: per-op definitions, live-measured shape/batch distribution, reference implementation, tolerance and harness, with the provenance of every shape.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. If it
refuses a result that is right, the bar is wrong: the executing agent says so in
the handoff README and reports it to the requester (the package owner fixes the
`args` and records why); do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.

## Calibration

Deliberately LIGHT (user 10-29): agent_sys requires README sections Purpose, Interface, Boundary and items/codes; nothing else is gated.
