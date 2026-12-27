# What an experiment decides

**Tags** `scope:di` `goal:max-tput` `kind:workflow` `stage:all` `method:measurement` `method:ab` `method:goodput` `bottleneck:correctness`

A run contains observations. A comparison states which arms share a control.
A decision records what the comparison supports and what must be measured next.
Use the source [AgentX evidence contract](../../handoffs/_pd-archive/assets/handbook/references/evidence-contract.md)
and the [experiment review task](../../tasks/agentx_experiment_review/README.md).
Keep the following fields for each decision.

| Field | Record |
| --- | --- |
| Proposal | Opposing hypotheses, currently binding stage, diagnosed workload phase, expected direction, and the cheapest result that could refute each hypothesis. |
| Control | Comparator run ID, effective config, model and image identities, device set, load, real/simulated acceptance, cache and warm-start regime. |
| Instrumentation | Counter meaning, rank coverage, timestamp domains, observation window, overhead, executed backend and what is missing. |
| Outcome | Phase metric and score, completion/error counts and cohorts, quality and goodput, replications or spread, and exact scope of the claim. |
| Feedback | Keep, reject, neutral, invalid, or open. Identify the next discriminator, affected nodes and any change to the champion. |

## Select the comparison class

- **Matched.** Same workload, nodes, topology, acceptance, cache/restart
  regime and fixed load. One difference and verified engagement. Use for
  marginal attribution. Replicate and quote spread when the effect is small.
- **Directional.** At least one confound remains. Record it precisely and use
  this evidence to prioritize the next matched arm. A run on different nodes
  cannot isolate a 1% config effect on a noisy workload comparison.
- **Operating point.** Compare a sweep frontier or two qualified peaks.
  Retain the delivered workload distributions and distinct concurrencies.
  This supports the operational choice and does not isolate a knob.
- **Historical.** Useful engineering precedent across versions, deployments
  or nonrepeatable windows. Preserve the captured evidence and note which
  inputs a reader must reconstruct. Older second-hand evidence can raise a
  hypothesis without establishing its gain.

## Score closed-loop work at the right boundary

For short output turns with long input contexts, total tok/s can track
completed requests times mean ISL much more closely than GPU output rate.
Include input and output tok/s per allocated accelerator, turns/s, hit input
and mean or quantile ISL. If concurrency increases, a worse TTFT or slow
tool phase changes request arrival rate and session progression. Compare
cohorts by context band and measure cumulative failures. ITL or TPOT of
survivors can improve after longer requests fail. Check the failure cohort
before calling that a performance gain.

For queue estimates, use a warm steady window and its own population's
crossing rate. Approximate mean residence by occupancy divided by rate.
Validate an estimate against timestamped events across the relevant role.
Ranks with replicated accounting must be deduplicated before summing.
Joint prefill and decode wait stages can overlap and need separate
boundaries. See the [bottleneck-localization handoff](../../handoffs/glm-5-2/bottleneck-localization/README.md)
and the [flow diagnoses](../../README.md#find-candidate-solutions).

## Distinguish sealing, feature engagement and deployment quality

A sealed artifact passed its bound validators at the recorded content
digest. Some legacy gates only assert the required keys and files. When
redacting a source, preserve the historical validator scope and audit the
new bytes. A digest, a dry run and a shell syntax check establish distinct
properties. Only a run with the agreed model quality and real-acceptance
gates qualifies a serving configuration.

The [PD evidence map](../../README.md#find-candidate-solutions) connects the source's observations,
negative results, methods and command handoffs. The expanded report package
verifies schema, evidence references and recomputed outcomes. Run it when
the result should be consumed by downstream work.
