# Establish the serving baseline

Read `INFERA_MISSION_FILE`. Use the canonical Task `serving-experiment`
in the Wiki at `$INFERA_CHECKOUT/agent_sys/inference_wiki` for the baseline
launch, workload measurement and evidence contract. Consult
`tooling-preflight`, `gemm_retune`, `trace-analysis` and
`queue-residence` for the applicable setup and initial observations. Gather missing user constraints, model metadata,
engine and hardware sources, and comparable starting configurations. Read and
respect the user's workspace rules. Record the workload digest, scoring
interval, error classification, SLOs, budget and stopping conditions.

Locate the approved engine, weights, devices, router, launcher and artifact
paths. Use the exact engine container. Check the tools and role permissions
before booting. Verify an eligible starting configuration or record a blocker.
Use the two-request serving smoke at
`$INFERA_CHECKOUT/agent_sys/inference_wiki/utils/serving_smoke.sh` and check
role registration, transport and effective dispatch separately. No larger
correctness suite is required merely to enter the optimization loop.

Warm the expected graph and cache shapes, check GEMM dispatch and save stock
before tuning. Collect a profiler-off baseline and repeat it sufficiently to
estimate noise. For maximum throughput, bracket its highest admissible
concurrency and a nearby overloaded point. Keep all measured arms and
distinguish an eligible peak from the largest raw score.

Write the accepted baseline to `AGENT_SYS_OUTPUT_SERVING_BASELINE` using
`assets/record-format.md`. Keep provenance, launch and raw results through the
approved experiment packup. If no viable baseline passes the routine smoke
or the user has not provided required inputs, report the reason and leave
baseline unsealed rather than entering tuning with invented values.
