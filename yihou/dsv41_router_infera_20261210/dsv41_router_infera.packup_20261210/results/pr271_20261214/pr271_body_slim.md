## Problem

SGLang >= 0.5.23 renders DeepSeek-V4.1 chat through DeepSeek's `deepseek-recipe` (`DeepseekV41Encoding`), not `encoding_dsv4.py`. The router matched V4.1 checkpoints as DeepSeek-V4 and rendered the V4 format.

The V4.1 format differs from V4:
- a `<｜System｜>` token opens the system turn;
- tool blocks are `<｜DSML｜ calls>`;
- tool results are sent as user turns;
- in thinking mode every prompt opens with a reasoning-effort line.

Two engine environment variables decide that first line, and neither shows in a request or in server info: `SGLANG_DEFAULT_THINKING` and `SGLANG_DSV41_REASONING_EFFORT`.

Observed on a DeepSeek-V4.1-Flash PD run: `infera_router_render_parity` was 0 on every worker, so kv-aware could not score any prefix.

## Fix

**Contract:** for a DeepSeek-V4.1 request the router produces exactly the engine's prompt ids, or returns None and routes the request on load. It never produces wrong ids.

- **`encoding_dsv41.rs`** ports recipe 0.2.0's V4.1 render and SGLang's request handling around it (sglang `6be0d75ae0`):
  - effort tiers and budgets;
  - `chat_template_kwargs` thinking and effort;
  - the top-level `reasoning_effort` field, normalized as `ChatCompletionRequest` does (an effort sets `thinking` before the server's default kwargs are merged);
  - a trailing assistant turn re-sent as a user turn;
  - tools and `tool_choice` (none / required / named);
  - billing-header stripping, merging of consecutive user turns, tool results put in call order;
  - tokenization as recipe's `PromptTokenizer` does it: plain regions without the added vocabulary, special ranges as ids, an integer budget spliced into the ids.
- **Declined (routed on load)** where the router cannot match the engine exactly:
  - images, prefix continuation, `task`, JSON response formats;
  - `reasoning` / `thinking` request fields;
  - numeric-string efforts;
  - tool schemas with non-standard `type` values (SGLang rewrites aliases such as `varchar`) and any truthy `strict`;
  - V4.1 `/v1/responses` bodies;
  - shapes the engine refuses.
- **Engine version gate:**
  - Older SGLang (for example Infera's default 0.5.22 image) renders V4.1 with its own encoder and tokenizes the whole string, so a V4.1 worker below the recipe path is recorded as render-parity Diverged and routed on load.
  - A V4.1 worker is hashed only after its render probe is Confirmed.
  - The probe sends V4.1 workers a thinking-mode body, so it can see a wrong effort setting.
- V4.1 workers on vLLM or ATOM are never render-probed, so they are routed on load.
- **Detection:** V4.1 is detected the way sglang's `is_deepseek_v41_arch` does it (`model_type` `deepseek_v41` or an arch containing `DeepseekV41`), before the V4 check. `INFERA_KV_CHAT_ENCODING=dsv41` forces it.
- **Flags:**
  - `--kv-default-thinking` / `INFERA_KV_DEFAULT_THINKING` mirrors `SGLANG_DEFAULT_THINKING`.
  - `--kv-dsv41-reasoning-effort` / `INFERA_KV_DSV41_REASONING_EFFORT` mirrors `SGLANG_DSV41_REASONING_EFFORT`.
  - The Python launcher forwards them only when set.

**Behaviour change:** V4.1 checkpoints no longer go through the V4 encoder.

## Tests

- `tests/dsv41_parity.rs` + `tests/fixtures/dsv41_recipe` (`gen.py`): the goldens run through sglang's request model and the recipe renderer.
  - Cases: plain, each effort path, kwargs thinking on/off, server-default kwargs, system / developer / billing header, multi-turn, tool calls with reordered results, `tool_choice`, special-token spellings in text, grounding tokens.
  - Every decline rule has a case: either an engine refusal or a router decline.
  - Prompt text is byte-exact; token ids are exact with the DeepSeek-V4.1-Flash tokenizer (`INFERA_DSV41_TOKENIZER_DIR`).
- Unit tests cover the decline rules, the version gate and Confirmed-only hashing.
- Gates run clean: `cargo test --locked -p infera-router` (lib 445, dsv41_parity 2, functional 51, render_probe 16, kv_event_zmq 4), `cargo clippy --all-targets -D warnings`, `cargo fmt --check`, `pytest tests/unit/server/test_launch_rust.py` (40).

## Review history

- An external review at `38d246cdc` raised four issues: reasoning normalization, the legacy tokenizer path, tool-schema normalization, and a shared cache budget. All four were fixed in `5a53a3c9c..937bcac4e`.
- The PR was then slimmed (now about 1,040 lines of implementation and 1,260 lines of tests, after the second review) (from about 2,200 / 9,900). Rare request shapes are now declined instead of ported.
- The DeepSeek-V4.1 plain-region encode cache is removed from this PR. It cut an agentic follow-up turn at 163k tokens from 161 ms to 3.8 ms, and will come as a separate PR. Without it, V4.1 chat is encoded in full on each request (in `block_in_place`).

## Second review (12-14, at `84c55bec3`)

- **[P1] Effort precedence:** client `chat_template_kwargs.reasoning_effort` > client field > server default, as `serving_chat` pops the client's kwargs effort onto the field before merging the server defaults. A worker default effort no longer makes the router decline the probe body that sets an explicit effort, so the probe no longer records the worker as Diverged. The goldens cover kwargs-vs-field-vs-server combinations on both pins. The engine side of these goldens mirrors serving_chat's pop / setdefault / promote logic.
- **[P2-a]** A pick that includes any non-Confirmed V4.1 worker hashes none of its targets, so the load charge is symmetric. In a mixed-version fleet such picks lose KV scoring.
- **[P2-c]** The V4.1 version gate applies only to rendered requests. Completions with an integer `prompt` are hashed directly on any worker.
- **[P2-b]** Shared by all models and engines: a body with `messages` plus a `prompt` or `input_ids` is routed on load. The hasher cannot tell which endpoint the body was sent to, and SGLang uses chat `input_ids` while vLLM and ATOM ignore them.
- **[P2-d]** Shared by all SGLang workers: a worker whose engine version changed in place is re-probed on the next discovery publish (see Not addressed, item 5).
- A kwargs numeric-string effort (for example `"30"`) now renders; only a numeric string in the top-level field is declined.

## Not addressed

1. `--router-tokenize` still refuses native-encoder models, V4.1 included.
2. Not yet run against a live engine.
3. Goldens cover two engine pins: sglang `6be0d75ae0` + deepseek-recipe 0.2.0 and `5d521f0d2a` (1.0) + sgl-deepseek-recipe 0.2.1. Every case either pin runs renders or is refused the same way. For 1.0, an assistant tool call with no name is now declined, because 1.0 refuses it (`8da0649395`). Tools declared in system messages (`da52796a05`) were already declined. Later engines pass the version gate and are guarded only by the per-worker render probe.
4. `/v1/responses/input_tokens` answers 503 for V4.1, because V4.1 Responses bodies are declined.
5. Changing a worker's image in place is caught only when it changes the engine version. The worker is re-probed on the next discovery publish; this costs one `/server_info` read per already-probed SGLang worker per publish, for all models. It is NOT caught when:
   - a restart keeps the same version but changes `--default-chat-template-kwargs` or env defaults;
   - the version read fails during that publish (there is no retry);
   - the worker's first probe never read a version;
   - the restart triggers no discovery event.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
