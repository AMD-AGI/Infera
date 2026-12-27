# check_kernel_profile

Judges `kernel_profile` (reproducible): A kernel/operator profile: tool and profiler used, operating point, ranked ops/kernels with shares per phase (draft/verify/extend or prefill), shapes, communication share, what could not be seen (graph replay), and the targets it suggests.

Generic declarative check (`assets/lib/handoff_check.py`), configured by this
validator's `args` in the task YAML:

```yaml
forbid_placeholders: true
forbid_secrets: true
json_files:
  items/result/summary.json:
  - status
```

**Calibration.** It checks presence, structure, parseability and stated bounds —
what any correct result satisfies — never wording or an exact number. This
package sets no line floor. If it refuses a result that is right,
the bar is wrong: fix the `args` and record why, do not pad the handoff.

Reasons are written to `validator_report.txt` in the validation zone.

## Calibration

Deliberately LIGHT (user 10-29): a parseable summary.json with a status, no secrets; agent_sys adds README sections and result/env items.
