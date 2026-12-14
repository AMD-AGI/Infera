# DeepSeek-V4.1 chat render: sglang 6be0d75ae0 + deepseek-recipe 0.2.0 vs 5d521f0d2a (1.0) + sgl-deepseek-recipe 0.2.1

Scope: every file on the V4.1 chat render path. Question per difference: can it change the
prompt or ids of a shape the router hashes (a `/v1/chat/completions` body, incl. the chat body
the router's own `/v1/messages` translation forwards)?

Method: `git log/diff 6be0d75ae0..5d521f0d2a` on the files below (read in full); recipe
sdists diffed (`recipe_src/deepseek_recipe-0.2.0` vs `dl021/src/sgl_deepseek_recipe-0.2.1`);
then goldens for both pins from one case list (`gen.py --pin`), compared case by case.

## Result

All 66 cases come out identical on both pins except one: an assistant tool call with an empty
`function.name` (6be0d75 renders it, 1.0 refuses it with 400). The router now declines it on
both. Every other difference is outside the hashed shapes or does not change the render.

## recipe 0.2.0 -> sgl-deepseek-recipe 0.2.1

- Package renamed (`deepseek-recipe` -> `sgl-deepseek-recipe`); import module still
  `deepseek_recipe`; `__version__` 0.2.1.
- `deepseek-recipe-encoding` crate (the renderer and tokenizer): no change.
- `output_constraint.rs`: `resolve_output_constraint` takes `protocol_tool` (the Responses
  client `tool_search`); chat conversion passes `None` -> chat unchanged. Output constraint
  only, not the prompt.
- `responses/request/{convert,tools}.rs`, `anthropic/messages/request/convert.rs`: native
  Responses / Messages conversion. Router declines V4.1 Responses bodies; it never forwards to
  the engine's `/v1/messages` (it translates to chat). Not hashed.
- python binding: new `namespace_tool_map` getter. No render effect.
- Wheel python files equal the sdist's; only `_native.pyi` differs from 0.2.0.

## serving_deepseek_recipe.py (da52796a05, 219b6a6b91)

- `tool_choice` is now always forwarded to recipe (before: only with request tools). With no
  tools the request model sets `tool_choice` `"none"` (so it is in the wire dump) -> 1.0
  forwards `"none"` for every tool-less request, and `"none"` with tools that `serving_chat`
  dropped. Golden cases `tool_choice none`, `tool_choice none without tools`,
  `tool_choice auto without tools`, `plain chat` etc.: identical on both pins. No change.
- `_effort` refactor: a budget now passes `BUDGET_TIER` explicitly; recipe's `convert` set
  the same tier for a budget before. Budget cases identical. No change.
- `encode_native` / `_native_callable_names` / parser `callable_names`, `parse_json_output`:
  native Responses/Messages rendering and output parsing. Not hashed.

## parser/deepseek_recipe_renderer.py (da52796a05, 219b6a6b91)

- Tools declared inside system messages (`_take_message_tools`, `_declare_message_tools`):
  1.0 renders them (deferred tools; not rendered for the golden, declined). The router declines a system/developer
  message carrying `tools` -> correct on both (case `system message tools`, declined).
  `tools` on a non-system message: 1.0 strips it, 6be0d75 passes it to recipe;
  the prompts are identical (new case `user message tools`), router renders it. No change.
- Conversion errors re-located to the request's message index: error text only.
- `convert_native`, `loaded_tools`, `_with_host_settings`, `image_urls`: native paths / refactor.
- Install hint text. No change.

## chat_encoding_adapters.py

- `NativePrompt`, `NativeRequestEncoder`, `native_encoder`: native paths. Inkling2/Ernie
  builders: other models. No V4.1 chat change.

## protocol.py

- `ChatCompletionMessageContentThinkingPart` removed: 1.0 refuses a `thinking`/`reasoning`
  content part (checked: 6be0d75 accepts, 1.0 422). Router declines any non-text part on both.
- `validate_assistant_tool_call_names` (8da0649395): 1.0 refuses an assistant tool call
  without a non-empty string name, also in a trailing assistant turn (whose calls the adapter
  drops, so 6be0d75 renders the request). Router change: decline such a message (case
  `unnamed call in history`, declined; 6be0d75 rendered / 1.0 refused before the change).
- `data_parallel_rank` field removed: `ChatCompletionRequest` ignores extra fields (checked on
  both), so no render effect.
- `response_format.schema` validation (8a29a29f67): JSON formats are declined by the router.
- New private attrs (`_prompt_closed_reasoning`, `_input_image_data`,
  `_drops_unlisted_tool_calls`), sampling-mask fields, usage, classify/rerank, Responses tool
  search types: no chat render effect. `normalize_reasoning_inputs`,
  `set_tool_choice_default`, reasoning_effort validators: unchanged.

## serving_chat.py

- Default kwargs merge moved into `_apply_request_defaults` verbatim (also used by the native
  path). Same order, same logic. No change.
- `prepare_native_prompt`, `native_tool_loading`, `_drops_unlisted_tool_calls` in the parser
  decision: native paths / output side.
- Toggle mode `"reasoning"` accepted: not the V4.1 mode; `_thinking_requested` unchanged.
- GigaChat4 tool ordering, sampling mask, stop-string list fix, streamed tool-call segments
  (5ceb14e1ad): other models / output side.
- Tool selection block (`effective_tools`, named choice filter): byte-identical.

## function_call/utils.py

- `convert_string_union_value` and helpers (0745bfe49b): output parsing. No render effect.

## Version gate

`dsv41_recipe_path` accepts `1.0.0` and `1.0.x.devYYYYMMDD` (existing unit test); no
tightening needed since 1.0 renders every hashed shape like 6be0d75.
