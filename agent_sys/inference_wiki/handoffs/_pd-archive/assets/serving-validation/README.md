# Serving checks in a staged PD task

Run the bundled smoke through the owned OpenAI-compatible router after
launch or a change to the effective serving path. It sends a basic
completion and a single-use known-answer needle. Each answer must match
after trimming whitespace and report `finish_reason=stop`. A timeout,
truncation or wrong answer fails the smoke. Use the caller's approved
secret mechanism to set `INFERA_API_KEY` if the router requires it.

```sh
export INFERA_API_BASE="${ROUTER_URL%/}/v1"  # ROUTER_URL has no /v1 suffix
export INFERA_MODEL="$MODEL_ID"
NEEDLE_FILLER_LINES=64 sh "$AGENT_SYS_TASK_PACKAGE/assets/serving-validation/serving_smoke.sh"
```

Choose filler length within the deployed model's actual context window.
For cache, transfer or chunk-boundary changes, choose a length that
crosses the affected boundary. Record both outcomes, the candidate and
its effective flags, the endpoint role and the acceptance mode. Treat a
measurement whose smoke failed or was skipped as exploratory.

## Milestones and final qualification

Use native speculative acceptance on the exact selected configuration.
Exercise the changed roles and ranks, long and mixed context, cached and
cold prefixes, prefill chunk boundaries and affected scheduling or
backend paths. Apply the configured model-quality and request-error
gates. Preserve any forced-acceptance measurements as timing evidence
with their independent calibration and quality boundaries.

A risk-based soak is appropriate when the suspected failure is rare and
the run fits the agreed budget. For the final result, repeat profiler-off
end-to-end measurements at the agreed workload and operating point.
Record goodput, latency, quality, error counts and the exact launch
configuration. If the gate fails, keep that failure with its control and
continue from the last qualified result.
