# Qualify and package the selected serving stack

Read `INFERA_MISSION_FILE` and the staged baseline and tuning records.
Reuse the canonical `serving-experiment` Task in the checked-out Wiki for
the final repeated serving run and `agentx_experiment_review` for the
comparison review. Confirm
their baseline IDs and selected incumbent. Rebuild or restart the exact
candidate with pinned versions, effective argv and the agreed operating point.

Repeat profiler-off serving runs. Hold workload, denominator and timing
boundaries fixed. Use native speculative acceptance when MTP is applicable
and validate affected ranks, backend, precision, cache/chunk behavior and
long inputs. Run the approved model quality checks, goodput and latency gates.
Report the recorded quality and transport evidence and any scoped omissions.

If the candidate fails, select a previously strictly qualified stack or
report that no stack can be qualified. Record the failed candidate and judge
the fallback within its validated scope. Keep forced-acceptance timing results
separate. Preserve the reproducible launch and environment and use the
approved packup skills. Ask before publication.

Write `serving_qualification` to `AGENT_SYS_OUTPUT_SERVING_QUALIFICATION`
using the record format. The package's CPU validator checks status and required
fields. Independent review of the measured evidence determines qualification.
