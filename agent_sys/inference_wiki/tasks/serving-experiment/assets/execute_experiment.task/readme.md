# Execute the assigned serving experiment

Read `INFERA_EXPERIMENT_REQUEST`, user mission, workspace rules and the
canonical Wiki Task `tasks/serving-experiment/README.md` in the specified
`INFERA_CHECKOUT`. The requested change and its inputs are chosen by the
caller. Resolve the authorized allocation, engine/image/model, workload,
control ID, intended experiment and output storage before using resources.

1. Locate a matching recipe or historical Handoff and inspect the actual
   engine source and config relevant to the change. Pin commands, runtime,
   build and patch/overlay identity. Record how the new configuration is
   installed and how to reverse the change within the authorized workspace.
   Record actual worker/rank mapping, transport and effective dispatch.
2. For a proposed matched comparison, match the workload, concurrency,
   hardware and scored interval, acceptance, cache and warmup conditions,
   then record the actual configuration diff. For an operating-point sweep
   or topology change keep the changed dimensions explicit.
   Verify the actual job/node first-round status and reuse the same warmed
   allocation for the control and treatment where applicable. A new job
   after preemption may require renewed warmup. Record A/A repeat noise or
   an A/B/A control bracket for small-effect candidates. For an isolated
   stage test retain the actual model runner, graph, workload and precision
   scope before any serving attribution.
3. Launch only the approved serving stack. Verify endpoint health and run
   the serving-smoke Task with the agreed model. Check application and
   actual dispatch independently. A failed smoke is evidence and blocks
   a qualified comparison. Label any deliberate simulated acceptance
   measurement as timing evidence.
4. Collect the requested benchmark window with profiler off for a serving
   score. Retain actual argv, status, rank-local logs and metrics, client
   request export, and available counters, using the approved artifact
   directories. Record run IDs, scored duration, exact metric contract
   including all allocated accelerators where applicable, input/output
   tokens, offered/completed requests, user SLO, errors and gate status.
   For a user-authorized profiling arm, record instrumentation and keep
   its timing separate from the serving score.
5. Record the actual result, including null or unavailable measurements
   with reasons, controlled differences and uncertainty. Describe any
   execution failure and preserve its evidence. Do not type a result from
   historical priors. Use the output contract in `assets/record-format.md`
   and the approved packup protocol. Leave an unexecuted request unsealed.

Write `serving_experiment_record` at
`AGENT_SYS_OUTPUT_SERVING_EXPERIMENT_RECORD`. Reusable bottleneck decisions
and optimization relationships belong to the calling Workflow and Graph.
