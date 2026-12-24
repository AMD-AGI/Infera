# Serving experiment record

Write a structured-text Handoff with `README.md` including nonempty
`## Purpose` and `## Schema`, and `items/text.json` with the following fields.
Use actual run IDs and evidence references. Keep release eligibility,
redaction and source revision information within the standard packup.

| Field | Value |
| --- | --- |
| `run_id` | Nonempty identifier of actual execution. |
| `status` | `measured`, `failed` or `invalid`. A failed/invalid arm has a nonempty `reason`. An unexecuted request remains unsealed. |
| `deployment` | Object with nonempty `model`, `engine_revision`, `image_digest`, `hardware`, `layout`, `launch_recipe` and positive integer `accelerators`. Include references for effective config, device assignments and actual dispatch. |
| `workload` | Object with nonempty `identity`, `load` and `window_policy`. |
| `objective` | Object with nonempty `metric`, `unit` and `direction` (`increase` or `decrease`). |
| `control` | Object with `kind` (`baseline`, `matched`, `operating-point`, or `unmatched`). For a comparison require nonempty `run_id` and `conditions`. |
| `change` | Object with nonempty `description`, `effective_evidence`. Record if actual dispatch could not be established. |
| `measurement` | Object with `acceptance` (`native`, `simulated`, `not-applicable`, or `unknown`) and boolean `profiler_off`, plus gate outcomes and actual measured metrics. For measured arms include finite `duration_seconds` >0 and finite nonnegative `score` in the declared metric and unit, and `goodput_passed` (true/false/null) with `goodput_evidence`. |
| `smoke` | Object with boolean or null `completion` and `needle`. Null means not performed, requires recorded reason. Measured scoring arms require passing smoke. Record the effective `max_tokens` (positive integer) and `chat_template_kwargs` (object or null for omitted). These fields are optional for historical records. |
| `evidence` | Nonempty list of artifact paths, run IDs or Handoff references. |
| `limitations` | List of nonempty descriptions of incomplete, incomparable or unverified conditions. |

Store the actual measurement window, counters, throughput/latency
percentiles, request success/error counts, acceptance mode, comparator
conditions and verification status as additional evidence fields or
referenced artifacts. A result measured with simulated acceptance or
sampling overhead retains its separate scope. A `measured` status
describes available recorded data, while the calling Workflow or independent
review decides admissibility and final qualification.
