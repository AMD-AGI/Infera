# Check correctness at the right depth

**Tags** `scope:di` `goal:max-tput` `kind:workflow` `stage:all` `bottleneck:correctness` `method:smoke` `method:needle` `method:milestone-validation`

| When | Required evidence | What it supports |
| --- | --- | --- |
| Launch, routine knob change, or diagnostic iteration | One `curl` completion and a known-answer needle through the router. Check transport health and effective feature dispatch alongside them. | Operational viability for the next experiment. Record smoke pass/fail. |
| Stage milestone selected for reuse | Strict tests on the exact chosen configuration with native speculative acceptance, model-quality checks, representative long prompts and the affected rank, cache, backend and chunk boundaries. | A reusable stage result in its measured envelope. |
| Final handoff | The same strict suite on the final serving stack, plus repeated profiler-off end-to-end measurement at the agreed workload, operating point, goodput and latency gates. | A qualified final result with recorded scores and correctness bounds. |

## Routine iteration

Use the same lightweight smoke for a fresh baseline or candidate after a
change to its effective launch. This is intentionally two requests.
Use native acceptance as the normal serving measurement mode. If a
workload contract requires forced acceptance, treat its score as timing
evidence and record the mode and calibration separately. Run the full
real-acceptance suite on the unchanged candidate at the agreed milestone
or final handoff. The lightweight smoke can be repeated during
debugging without adding the full suite to every optimization round.

Run against the owned OpenAI-compatible router. Supply filler counts
appropriate to the supported context. For an ordinary change, a small
needle is enough. A change involving cache, transfer or chunk boundaries
makes a targeted longer needle more useful.

```bash
INFERA_API_BASE=http://127.0.0.1:8000/v1 \
INFERA_MODEL="$MODEL_ID" \
NEEDLE_FILLER_LINES=64 \
sh agent_sys/inference_wiki/utils/serving_smoke.sh
```

Each response must contain exactly the requested answer after whitespace
trimming and report `finish_reason=stop`. The needle uses a fresh passkey
per invocation. Both requests are attempted. For reasoning models, set
`INFERA_SMOKE_MAX_TOKENS` to a sufficient output budget (default 512), or
set `INFERA_SMOKE_CHAT_TEMPLATE_KWARGS` to an engine-supported JSON object
such as `{"enable_thinking":false}` if the task permits disabling thinking.
The [serving smoke task](../../tasks/serving-smoke/README.md)
records the shared script, expected responses and evidence limit.

Record the candidate ID, effective engine flags, endpoint role, native or
forced acceptance, both HTTP/error outcomes, needle length and outcome.
Include the reported `max_tokens` and `chat_template_kwargs` so the smoke
can be repeated with the same reasoning settings. For a failed answer,
use the reported token count and finish reason to distinguish budget
exhaustion from an incorrect answer.
When either request fails, check the serving configuration or run a small
discriminating diagnostic. Mark an unverified serving result as exploratory.
For authentication, put the value in `INFERA_API_KEY` through the approved
secret mechanism.

## Milestones and final qualification

Use native acceptance on the exact selected stack. Re-run the affected
roles, mixed and long contexts, cached and cold prefixes, prefill chunk
boundaries, scheduling paths and actual supported ranks. Compare output
to a reference with the agreed sampling and quality limits. Check
timeouts and known rare failures using a controlled soak only when the
failure mode and user budget call for it. Preserve results with context
and record what passed. Save the verified setup and exact launch recipe.

If the suite fails, keep the failure with its selective control and use
the last qualified stack. The [archived GLM-5.2 correctness suite](../../handoffs/_pd-archive/assets/handbook/handoffs/correctness-gates/README.md)
shows what the strict stage/final gate can cover. Its individual counts
and historical gating schedule describe that source effort. This guide
uses the lightweight iteration gate above.
