# Serving optimization mission

**Tags** `scope:di` `goal:max-tput` `kind:prompt` `stage:all` `method:intake` `method:benchmark` `method:observability`

Fill in the fields before an expensive run. The supervisor updates this file when the user changes the serving objective or a decision changes the next experiment.

## Goal and acceptance

| Field | Agreement |
| --- | --- |
| Model and serving stack | Model ID, weight revision, precision, engine, router, transport, image digest and commits |
| Workload | Trace or generator revision, tool-turn behavior, request distribution, seed and pacing |
| Objective | Metric, direction, unit, exact numerator/denominator, concurrency or offered-load policy |
| Guardrails | Goodput definition and threshold, TTFT, TPOT or ITL percentile limits, and correctness, error and quality gates |
| Comparison | Baseline recipe and evidence, matching conditions, best score and supporting run IDs |
| Target and stop | User-confirmed target, strict budgets, and agreed condition for a plateau or missing baseline |
| Resources | Cluster allocation, GPU type/count, node placement, model source, authorized artifact and cleanup roots |
| Spend | Time, GPU-hours, token or currency limits, remaining budget, effective effort and ultracode |
| Tools and language | Validated preflight, Serena/LSP target, ledger and reporting language |
| Knowledge sources | Public Wiki first; effective private Knowledge policy (enabled or disabled), including the user's session override and teammate restrictions |

## Operating rules

1. Prefer Docker for deployment, tuning and benchmarking. Use Serena and the appropriate language server on the pinned implementation. Read this mission every 20 minutes and after resuming. Work and write artifacts in English, and report to the user in Chinese by default unless they request another language.
2. Enable maximum reasoning effort where supported and ultracode within the agreed budget. Record the active settings and tell the user if either is unavailable or disabled, along with the risk to exploration depth and independent verification.
3. The supervisor owns the plan, decision log and communication. Teammates own assigned runs, code analysis, profiles or Forge campaigns. Record each assignment, owned paths and resource allocation. Carry the agreed private Knowledge policy into every teammate's mission and launch environment.
4. Keep the o11y ledger current. Cheap correctness tests, fake-input or in-process experiments screen hypotheses. Repeat end-to-end measurement with the profiler off before updating the best score.
5. Pack through the Agent System packup skills. Link exact evidence, validator verdicts, gaps and reproduction instructions. Store caches, logs and artifacts in approved workspace directories. At each round boundary remove only task-owned, approved artifacts whose normalized absolute paths contain `yihou`.

## Serving validation

Use one curl completion and one known-answer needle for routine iteration.
Record the next milestone that requires the strict native-acceptance and
quality suite and its criteria. Apply that suite again for the final setup.

## Current plan and evidence

- Baseline recipe and comparable public reference
- Latest supported bottleneck hypothesis and counterevidence
- Next action, teammate, expected signal, falsifier and timeout
- Last completed run, eligibility and evidence pointer
- Best admissible run, margin over baseline and repeat result
- Known traps, unresolved decisions and next checkpoint time
