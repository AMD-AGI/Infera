# Archived GLM-5.2 C104 serving records

The E1/E10 source experiment in this Handoff is projected into the native
serving-experiment and serving-optimization record shapes. The same
configuration IDs and exact measurements are used throughout.

- `serving_experiment_record`: the measured E10 candidate.
- `serving_baseline`: the repeated E1 control.
- `serving_tuning_evidence`: the observed transition from E1 to E10.

The timing runs use simulated speculative acceptance, separately checked
against the source's native capped-pool correctness gate. The source
records only a Docker image ID prefix and its historical image tag.
The exact digest, a full live user goodput target, and a new strict final
native-acceptance qualification must be obtained for a fresh deployment.
The records demonstrate actual accepted intermediate experiment outputs.

Use the corresponding exported native package with `astk check` and the
kind named by each subdirectory. Evidence references identify the original
canonical Handoff and source results.
