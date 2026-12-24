# check_research_report

Judges `research_report` (text): A cited, first-hand research report on one agent_sys topic, with the critic's verdicts applied.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: false
forbid_secrets: true
require_items:
- content
min_lines:
  items/content: 30
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. A line
floor is set well under a real result. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.

## Calibration (2026-10-20, dogfood of agent-sys-task-from-history)

- Positive control: the real `handoff.md` research report (+ critic) packed as a content dir
  (the original positive control). It FAILED the first bar:
  `items/content:49 still holds template text` — the report *quotes* the seal's placeholder
  `[More Information Needed]` as a fact. Decision: the bar was wrong. `forbid_placeholders` is off for
  this kind; the seal already refuses a README section that is the placeholder, and `require_items`
  refuses an empty `items/content`. After the change: PASS.
- `min_lines: items/content >= 30` is a stub floor: the thinnest real report (critic.md) has 93 lines.
- Negatives: `astk template` skeleton and an empty dir are refused by the seal pre-check (FAIL).
