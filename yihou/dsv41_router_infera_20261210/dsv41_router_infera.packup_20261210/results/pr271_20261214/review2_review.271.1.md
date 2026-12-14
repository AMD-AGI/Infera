# Infera PR #271 review

**Request changes before merging.** Reviewed the refactored head `84c55bec38c7979827cb02ebcf26da190c4c900f` against base `1a8811983396804446529259805b1a3f083a09e2` on December 14, 2026. [Pull request](https://github.com/AMD-AGI/Infera/pull/271)

## [P1] A worker's default reasoning effort can disable all KV scoring

With `--default-chat-template-kwargs '{"reasoning_effort":"high"}'`, SGLang keeps the probe's explicit top-level `"low"`. The router merges the worker's `"high"` into `chat_template_kwargs` and then declines the probe because the two fields disagree. The probe records `Diverged`, and the Confirmed-only gate disables KV scoring for every request on that worker. The local probe reproduced this on the request models and recipe renderers for both SGLang `v0.5.23` and `v1.0.0`. Resolve the client effort before applying worker defaults and add a worker-level test with a default that differs from the probe's explicit effort. [Effort resolution](https://github.com/AMD-AGI/Infera/blob/84c55bec38c7979827cb02ebcf26da190c4c900f/rust/router/src/encoding_dsv41.rs#L628-L638) · [Probe verdict](https://github.com/AMD-AGI/Infera/blob/84c55bec38c7979827cb02ebcf26da190c4c900f/rust/router/src/render_probe.rs#L559-L595) · [v0.5.23 replay](yihou/pr-271-review-20261214/refactor-84c55bec/runtime/reference-v0.5.23.json) · [v1.0.0 replay](yihou/pr-271-review-20261214/refactor-84c55bec/runtime/reference-v1.0.0.json)

## [P2] Mixed-version routing undercharges long requests sent to older workers

The policy charges a confirmed worker for every missed block. A worker excluded by the version gate gets an empty block list, so the same request adds one block to its recent load. In a local simulation with two initially idle workers and zero KV hits, the older worker received 98 of 100 long chat requests. Account for estimated input work on the fallback path in the same units as the confirmed path. [Version gate](https://github.com/AMD-AGI/Infera/blob/84c55bec38c7979827cb02ebcf26da190c4c900f/rust/router/src/policy.rs#L766-L787) · [Load accounting](https://github.com/AMD-AGI/Infera/blob/84c55bec38c7979827cb02ebcf26da190c4c900f/rust/router/src/policy.rs#L658-L675) · [Policy simulation](yihou/pr-271-review-20261214/refactor-84c55bec/runtime/policy-results.json)

## [P2] Match the token source SGLang uses for chat requests

SGLang uses client-supplied `input_ids` directly, while the V4.1 hasher still renders `messages`. Conversely, when a chat request also carries an integer `prompt` array, the shared hasher takes that array before it reaches the chat renderer. SGLang uses `messages` for that request. Both comparisons diverged at the third token of a 261-token prompt with the official Flash tokenizer. Select the input source according to the endpoint and fall back to load routing if the input source cannot be verified. [Router input selection](https://github.com/AMD-AGI/Infera/blob/84c55bec38c7979827cb02ebcf26da190c4c900f/rust/router/src/block_hasher.rs#L630-L638) · [SGLang input selection](https://github.com/sgl-project/sglang/blob/6be0d75ae060699396a6cab5f356ef499b90de5a/python/sglang/srt/entrypoints/openai/serving_chat.py#L1890-L1905) · [Token comparison](yihou/pr-271-review-20261214/refactor-84c55bec/runtime/reference-6be0d75.json)

## [P2] Pre-tokenized completions lose KV scoring behind the chat version gate

`/v1/completions` requests with an integer `prompt` array already carry the token IDs. They can use the existing direct hash path independently of the worker's chat renderer. The new gate applies to every V4.1 request. The same 4,096 IDs produced 256 blocks for a confirmed worker and zero blocks for an older worker in the policy simulation. Apply the recipe gate only to requests that depend on recipe rendering. [Gate in the policy](https://github.com/AMD-AGI/Infera/blob/84c55bec38c7979827cb02ebcf26da190c4c900f/rust/router/src/policy.rs#L770-L785)

## [P2] An in-place image change can retain the previous worker's parity verdict

The PR describes this limitation. The probe reserves work using the worker ID, model, KV event endpoint, block size, and DP metadata before reading the engine version. In a loopback test that simulated an in-place downgrade from `0.5.23` to `0.5.22.dev20261018` under the same registration, the worker kept its `Confirmed` verdict and the policy still generated 22 chat blocks. Bind the verdict to the worker process instance and re-probe when that instance changes. [Probe identity](https://github.com/AMD-AGI/Infera/blob/84c55bec38c7979827cb02ebcf26da190c4c900f/rust/router/src/render_probe.rs#L688-L709) · [Verdict reuse](https://github.com/AMD-AGI/Infera/blob/84c55bec38c7979827cb02ebcf26da190c4c900f/rust/router/src/render_probe.rs#L230-L241) · [Restart replay](yihou/pr-271-review-20261214/refactor-84c55bec/runtime/reference-6be0d75.json)

## Verification

- The local Rust suite passed 515 tests with 9 ignored on rerun, including both V4.1 parity tests with the official DeepSeek-V4.1-Flash tokenizer. The HTTP cache self-heal test timed out in the first run and passed on rerun. `git diff --check` passed. [Rust test log](yihou/pr-271-review-20261214/refactor-84c55bec/runtime/cargo-test-rerun.log)
- All 40 Python launcher tests passed. [Launcher test log](yihou/pr-271-review-20261214/refactor-84c55bec/runtime/pytest-launch.log)
- GitHub Rust, unit, and lint checks passed at review time. Engine and E2E jobs were queued. The local checks used CPU and a loopback mock worker. Live DeepSeek-V4.1 prefill/decode validation remains outstanding. [GitHub CI](https://github.com/AMD-AGI/Infera/actions/runs/49253481682)
