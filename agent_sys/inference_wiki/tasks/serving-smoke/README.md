# Check one completion and one needle through the router

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:e2e` `stage:all` `bottleneck:correctness` `method:smoke` `method:needle` `role:diagnostic`

## Purpose

Check that an iteration can proceed after changing the effective serving configuration. Keep strict model and serving qualification for milestones and the final result.

## Inputs and prerequisites

A task-owned OpenAI-compatible router, model ID, supported context length, curl and jq. Use the approved secret mechanism if the endpoint requires a token.

## Procedure

Set `INFERA_API_BASE` (including `/v1`) and `INFERA_MODEL`, then run `sh agent_sys/inference_wiki/utils/serving_smoke.sh` from the checkout. Set `NEEDLE_FILLER_LINES` for the relevant cache or chunk boundary.
For reasoning models, set `INFERA_SMOKE_MAX_TOKENS` to a sufficient total
generation budget (default 512) or use supported `INFERA_SMOKE_CHAT_TEMPLATE_KWARGS`
as a JSON object, with `null` omitting the field. The script attempts both
requests and reports failure if either fails its exact-answer and stop gate.

## Outputs and validation

Record both HTTP outcomes, exact-answer and stop verdicts, filler length and
effective candidate. Copy the script's `max_tokens` and `chat_template_kwargs`
into the smoke record. On a failed answer, inspect the finish reason, completion
token count and short content excerpt. A length stop can exhaust the generation
budget before a reasoning model returns its final answer. Keep credentials and
private inputs out of template options and shared logs. Inspect role
registration, actual transport and feature dispatch independently.
For Graph diagnosis, report these native smoke verdicts with the candidate,
measurement boundary, source artifacts and missing correctness coverage under the
[diagnostic observation contract](../diagnostic-observations.md).

## Examples and handoffs

- [Correctness gates with real acceptance](../../handoffs/glm-5-2/correctness-gates/README.md)

- [OffloaderV2 shuffled-weight metadata correctness regression](../../handoffs/glm-5-2/offloaderv2-shuffled-onload/README.md)
- [PP producer-event repair and corrected GLM serving stack](../../handoffs/glm-5-2/pp-chunk-wait-native-gate/README.md)
- [Kimi-K3.1 host-state allocation bring-up](../../handoffs/kimi-k3-1-pro/kimi-k3-1-pro-hicache-host-budget/README.md)
- [DSA padded-row correction under DP MTP](../../handoffs/deepseek-v3-2/dsa-padded-row-mtp-gate/README.md)

### Qwen3.8-Flash-Next on MI455X

- [Qwen3.8-Flash-Next SGLang FP8 QSA indexer cache on MI455X adds 3.0 % device KV](../../handoffs/qwen-3-8-flash-next/qwen38-fp8-qsa-indexer/README.md)
- [Qwen3.8-Flash-Next SGLang host-only Mamba radix checkpoints with a ROCm producer fence on MI455X](../../handoffs/qwen-3-8-flash-next/qwen38-host-only-mamba-ckpt/README.md)

## Similar tasks

[RDMA and GEM diagnosis](../rdma-mooncake/README.md) checks the physical route when a completion alone cannot establish it.

## Related tasks

[AgentX experiment review](../agentx_experiment_review/README.md) records the round's outcome and eligibility.

## References

[Serving validation policy](../../workflows/reference/validation.md) · [Script](../../utils/serving_smoke.sh).
