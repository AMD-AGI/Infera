# Serving workflow handoff records

For each named handoff, write a `README.md` with nonempty `## Purpose` and
`## Schema` sections and a JSON object at `items/text.json`. Use stable
configuration or run IDs. Record paths, content digests or run IDs for
the underlying evidence. Keep secrets and private payloads in their
approved locations and apply the normal packup review to anything shared.

| Handoff | Fields in `items/text.json` |
| --- | --- |
| `serving_baseline` | `baseline`, `metric`, `unit`, `workload`, `goodput_gate`, `noise_band`, `configuration`, `initial_bottleneck`, nonnegative numeric `score`, `smoke` with boolean `completion` and `needle`, and a nonempty `evidence` list. |
| `serving_tuning_evidence` | `baseline`, `selected`, `stop_reason` and ordered `rounds`. Each round supplies `control`, `observation`, `hypothesis`, `alternative`, `candidate`, `change`, `verdict`, `next_question` and `evidence`. Verdicts are `kept`, `neutral`, `rejected`, `invalid` or `open`. A kept round also supplies passing `smoke`, numeric `improvement_pct` in the favorable direction of the objective, and nonnegative numeric `noise_band_pct` measured in the same units. Improvement must exceed noise before advancing the incumbent. |
| `serving_qualification` | `baseline`, `selected`, `status`, `scope` and `evidence`. A `qualified` result adds `qualified`, `operating_point`, `metric`, `unit`, numeric `score`, `restart_recipe`, passing `quality_passed`, `goodput_passed` and `profiler_off` booleans, and an integer `repeated_runs` of at least two. Set `acceptance` to `native` or `not-applicable` with `acceptance_reason`. Record `fallback_reason` if the qualified stack differs from the selected one. A `no-qualified-stack` result instead records `reason` and leaves `qualified` and `score` absent. |

For each new smoke result, include `smoke.max_tokens` (positive integer) and
`smoke.chat_template_kwargs` (object or null for omitted). Historical records
can omit these settings.

All unspecified fields above are strings, except the numeric and boolean fields specified above and `evidence` which is a
nonempty list of artifact references. Round records can carry `cause_candidates` (cause IDs and uncertainty),
`relationship_ids`, `diagnostic_tasks` and `observation_reports` so subsequent
rounds can open the same graph relationships and evidence. Retain the
required baseline and round fields for native compatibility. Additional fields can carry latency,
input/output rates, scoring windows, failed cases and score distributions.
The CPU checks enforce coherence within each individual record. The qualification leaf independently reviews how the records agree. Measured claims retain their
separate run provenance, workload conditions and validator boundaries.
