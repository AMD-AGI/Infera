# Shared diagnostic observation contract

Each diagnostic Task reports what its observations can answer in the measured
scope, using a reusable output contract. The Graph links the resulting
observations to candidate causes and discriminating experiments. The Workflow
or reviewing agent can compare multiple causes and choose further diagnosis
when evidence is incomplete.

## Required report

Save a machine-readable observation report, associated raw or projected
evidence, and a brief interpretation. Task-specific structured handoffs can
retain their existing native fields and include this information in an
additional JSON artifact or in their own contract.

Use the [shared JSON Schema](diagnostic-observations.schema.json) to check
the portable report's common fields. Task-specific signal measurements and
coverage fields remain extensible. Structural validation checks recorded
fields, while evidence review determines whether observations support a
cause in the applicable measurement boundary.

| Field | Record |
| --- | --- |
| `schema_version` | Version of the observation format, currently 1. |
| `task` | Canonical diagnostic Task ID. |
| `boundary` | UTC start and end or explicitly identified measurement window, run or comparison IDs, included phase and cohort. |
| `sources` | Artifact paths or stable Handoff references from which observations came. Preserve digests or source revisions in the published Handoff. |
| `observations` | A list of measured or recomputed values, each with a stable `signal` name, measurement or summary, units, population, method and coverage as applicable. |
| `limitations` | Explicit missing, inaccessible, invalid, approximate or confounded evidence and implications for the diagnosis. |

Record engine/version, effective deployment layout, rank/population mapping,
workload, metric contract and applicable knobs with the report or its
referenced experiment record. For a comparison retain the control and the
changed dimensions. A report assembled from separate source windows records
those windows independently.

Each numerical observation must identify its actual measurement denominator.
Use null or an explicit unavailable status for an unavailable measurement.
Record sample counts and expected ranks or inputs when known. Never count
missing samples as zero. Distinguish a client-reported value, device span,
sampled gauge, estimated residence and inferred quantity by their method.
For example, a row from the queue tool includes the specific rank set,
complete and total scrapes, occupancy, declared crossing rate and estimated
seconds of residence. A trace report includes the selected request phase,
cancellation coverage, window membership and units. Use independent time
domains only after recording alignment or matching requests.

The optional `hypotheses` list may record an analyst's candidate cause
identifiers or descriptions, supporting and weakening observation references,
unknowns, and a discriminating next measurement. Multiple hypotheses and
incomplete observations are valid outcomes. A queue backlog, high D TPOT,
low utilization, or other single sign can motivate an investigation. A
cause judgment requires the actual supporting evidence and its remaining
alternatives. Consult the [shared Graph](../README.md#find-candidate-solutions) when selecting
implementation actions. Record the current scope with each judgment. The
Graph retains transferable reasoning, source-backed counterexamples and
solution relationships.

## Measurement and replay boundaries

Use the experiment's agreed score and quality gates for any performance
claim. A retained summary may allow exact arithmetic replay of a reported
comparison, but its source measurement still depends on the original
artifacts. Document a new observation from an actual trace separately from
recomputed quantities in an archived table.

- [Queue residence](queue-residence/README.md) preserves per-role and rank
  queue/population measurements, crossing rates and closure evidence.
- [Trace analysis](trace-analysis/README.md) preserves request cohorts,
  workload distributions, approximate decode context and matched log/profile
  observations.
- [RDMA and GEM](rdma-mooncake/README.md) preserves allocator, verified
  transfer attempts, rail/GID selection and physical counter intervals.
- [Calibrated profiling](calibprof_server_profile/README.md) and
  [kernel profiling](kernel_profiling/README.md) preserve ranked phases,
  graph buckets, dispatch, profile coverage and timing scopes.
- [Experiment review](agentx_experiment_review/README.md) distinguishes
  observed results and checked comparison arithmetic from causal conclusions.
