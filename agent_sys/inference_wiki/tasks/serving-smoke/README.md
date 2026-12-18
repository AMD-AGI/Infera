# Check one completion and one needle through the router

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:e2e` `stage:all` `bottleneck:correctness` `method:smoke` `method:needle` `role:diagnostic`

## Purpose

Check that an iteration can proceed after changing the effective serving configuration. Keep strict model and serving qualification for milestones and the final result.

## Inputs and prerequisites

A task-owned OpenAI-compatible router, model ID, supported context length, curl and jq. Use the approved secret mechanism if the endpoint requires a token.

## Procedure

Set `INFERA_API_BASE` (including `/v1`) and `INFERA_MODEL`, then run `sh agent_sys/inference_wiki/utils/serving_smoke.sh` from the checkout. Set `NEEDLE_FILLER_LINES` for the relevant cache or chunk boundary.

## Outputs and validation

Record both HTTP outcomes, exact-answer and stop verdicts, filler length and effective candidate. Inspect role registration, actual transport and feature dispatch independently.

## Examples and handoffs

**Simple tool**. Its two-request verdict belongs with the candidate's experiment. The [historical strict suite](../../handoffs/glm-5-2/correctness-gates/README.md) supplies stage and final examples.

## Similar tasks

[RDMA and GEM diagnosis](../rdma-mooncake/README.md) checks the physical route when a completion alone cannot establish it.

## Related tasks

[AgentX experiment review](../agentx_experiment_review/README.md) records the round's outcome and eligibility.

## References

[Serving validation policy](../../workflows/reference/validation.md) · [Script](../../utils/serving_smoke.sh).
