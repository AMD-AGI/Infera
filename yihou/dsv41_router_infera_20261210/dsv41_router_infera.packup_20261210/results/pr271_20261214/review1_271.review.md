# Infera PR #271 review

**I recommend requesting changes before merge.** The PR produces incompatible KV routing hashes for supported requests with explicit reasoning effort. Three additional issues affect the default SGLang image, tool schema parity, and the token cache memory budget.

Reviewed on December 14, 2026 at head `38d246cdca90d9be0dcdb6690075e582148c0c0e` against base `1a8811983396804446529259805b1a3f083a09e2`. [Pull request](https://github.com/AMD-AGI/Infera/pull/271)

## [P1] Apply SGLang reasoning normalization before building the prompt

SGLang's `ChatCompletionRequest` validator seeds `chat_template_kwargs.thinking` from an explicit `reasoning_effort` when the client leaves `thinking` unset. The Rust renderer falls back to the engine's environment default for those requests. `/v1/responses` has the same issue when SGLang constructs a chat request from `reasoning.effort`. The two token streams diverge inside the first KV block, so chained prefix hashes cannot match the worker's cache for the affected requests. [Rust renderer](https://github.com/AMD-AGI/Infera/blob/38d246cdca90d9be0dcdb6690075e582148c0c0e/rust/router/src/encoding_dsv41.rs#L900-L917) · [SGLang request validator](https://github.com/sgl-project/sglang/blob/6be0d75ae060699396a6cab5f356ef499b90de5a/python/sglang/srt/entrypoints/openai/protocol.py#L1240-L1294) · [SGLang Responses adapter](https://github.com/sgl-project/sglang/blob/6be0d75ae060699396a6cab5f356ef499b90de5a/python/sglang/srt/entrypoints/openai/serving_responses.py#L745-L775)

| Request | Default thinking | Router | SGLang | First differing token, zero-based |
|---|---|---|---|---:|
| Chat with `reasoning_effort: "low"` | Off | Chat | Thinking | 1 |
| Chat with `reasoning_effort: "none"` | On | Thinking | Chat | 1 |
| Responses with `reasoning.effort: "low"` | Off | Chat | Thinking | 1 |

Replay through SGLang's request model matched 39 of the 41 checked-in goldens. The `none` golden diverged, and the request model rejected the top-level integer budget of `30`. The same budget in `chat_template_kwargs` matched with thinking enabled. Apply request normalization before merging worker defaults and generate goldens through the pinned request model and recipe renderer. [Golden generator](https://github.com/AMD-AGI/Infera/blob/38d246cdca90d9be0dcdb6690075e582148c0c0e/rust/router/tests/fixtures/dsv41_recipe/gen.py#L101-L155) · [Request and token differential](yihou/pr-271-review-20261214/runtime/differential-results.json)

## [P2] Select the V4.1 tokenizer path for the worker's renderer

The default ROCm SGLang image pins `0.5.22.dev20261018` at `8dee3f6bdb`. Its V4.1 implementation tokenizes the complete rendered string. The PR selects recipe-style segmented tokenization based on model architecture alone. With the official Flash tokenizer and a user message that quotes the literal `<｜User｜>` marker, the previous routing path matched the pinned Python encoder and the PR diverged at token index 5. Make renderer selection depend on the worker's capabilities, with load-based routing for a renderer the router cannot reproduce. [Default image pin](https://github.com/AMD-AGI/Infera/blob/38d246cdca90d9be0dcdb6690075e582148c0c0e/deploy/docker/Dockerfile.sglang#L10-L22) · [Pinned SGLang encoder call](https://github.com/sgl-project/sglang/blob/8dee3f6bdb/python/sglang/srt/entrypoints/openai/serving_chat.py#L1646-L1672) · [Router detection](https://github.com/AMD-AGI/Infera/blob/38d246cdca90d9be0dcdb6690075e582148c0c0e/rust/router/src/block_hasher.rs#L535-L542) · [Legacy encoder differential](yihou/pr-271-review-20261214/runtime/legacy-results.json)

## [P2] Use the tool schema SGLang renders

SGLang normalizes tool parameter type aliases during validation. A property with `type: "varchar"` becomes `"string"` in the engine prompt, while the router serializes the original schema. The local comparison diverged at token index 227, so overlap scoring loses the block containing that token and all subsequent blocks. Pydantic also converts `strict: "true"` to a boolean, which the router's `as_bool()` guard misses. Reproduce the engine's schema normalization or decline KV hashing for tool schemas whose rendered form is uncertain. [Rust tool conversion](https://github.com/AMD-AGI/Infera/blob/38d246cdca90d9be0dcdb6690075e582148c0c0e/rust/router/src/encoding_dsv41.rs#L548-L561) · [SGLang schema validation](https://github.com/sgl-project/sglang/blob/6be0d75ae060699396a6cab5f356ef499b90de5a/python/sglang/srt/entrypoints/openai/serving_chat.py#L1089-L1103) · [Request and token differential](yihou/pr-271-review-20261214/runtime/differential-results.json)

## [P2] Enforce one byte budget across both token caches

The official Flash checkpoint includes a Jinja template, so the V4.1 chat region cache and the completion token prefix cache can both be active. `with_token_cache()` gives each cache the full configured limit. Both write their own usage to `infera_router_token_cache_bytes`. In a mixed chat and completion test with a 16 KiB limit, the two caches held 31,808 bytes in total by their own accounting, while the gauge showed 15,568 bytes. A deployment using the default 2 GiB limit can approach 4 GiB of cached entries. Enforce the configured budget across both caches and expose their combined usage. [Cache initialization](https://github.com/AMD-AGI/Infera/blob/38d246cdca90d9be0dcdb6690075e582148c0c0e/rust/router/src/block_hasher.rs#L577-L589) · [Region cache metric update](https://github.com/AMD-AGI/Infera/blob/38d246cdca90d9be0dcdb6690075e582148c0c0e/rust/router/src/region_cache.rs#L187-L193) · [Cache accounting sample](yihou/pr-271-review-20261214/runtime/cache-accounting.json)

## Verification

- Local `cargo test --offline --locked` passed 521 tests, with 9 ignored. All three V4.1 parity tests ran with the official DeepSeek-V4.1-Flash tokenizer at revision `314113f8`. [Cargo test log](yihou/pr-271-review-20261214/runtime/cargo-test.log)
- Local `tests/unit/server/test_launch_rust.py` passed 40 tests. `git diff --check` passed.
- GitHub Rust, unit, and lint checks passed at review time. Engine and E2E checks were queued. V4.1 verification covered request parsing, prompt rendering, token IDs, and cache accounting on CPU. A live V4.1 PD check remains outstanding. [CI run](https://github.com/AMD-AGI/Infera/actions/runs/49215399001)
