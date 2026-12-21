# check_inproc_tool_kit

Judges `inproc_tool_kit` (structured_text): Prepare Tool 2 and Tool 3 for the resolved SGLang decode image.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
json_files:
  items/text.json:
  - image_digest
  - engine_revision
  - tool2
  - tool3
  - limitations
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. A line
floor is set well under a real result. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.
