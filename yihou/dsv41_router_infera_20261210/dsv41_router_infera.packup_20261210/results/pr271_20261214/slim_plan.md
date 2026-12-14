# PR #271 slimming plan (from 937bcac4e)

Budget: IMPLEMENTATION < 1000 added, TESTS <= 2000 added (count_271.py).
Start: IMPLEMENTATION 2201, TESTS 9929.

## Reverted to origin/main (diff becomes empty)
- region_cache.rs (deleted), metrics.rs, token_cache.rs, token_cache_budget.rs (deleted):
  region cache goes to a later PR from backup/271-full-937bcac4e.
- responses_input.rs: shared /v1/responses change reverted; V4.1 Responses bodies are declined instead.
- render_variant.rs: per-variant `dsv41_recipe` flag dropped (version gate moves to the parity registry).

## Rewritten
- encoding_dsv41.rs (~1275 impl -> ~560): one Effort parser (env, kwargs, field via it);
  normalize_request only for the plain top-level `reasoning_effort` (tier or float in
  [0, 0.99], setdefault `thinking` = effort != "none", before the variant merge);
  `reasoning` / `thinking` fields, numeric-string field, non-dict kwargs declined;
  alias table removed: any non-standard / duplicated schema `type` anywhere in a tool's
  parameters, a non-false `strict`, system-message `tools` -> None; Python float formatter
  removed: floats JSON would print in exponent form or with >= 4 leading fraction zeros
  -> None; tool results put in call order inside convert (no separate sort pass);
  tool prompt and DSML call blocks via a `§`-template helper; JSON via block_hasher's
  PyJsonFormatter; docs compacted to source citations.
- block_hasher.rs (~290 -> ~100): Dsv41 { defaults, plain tokenizer }, one encode loop,
  budget splice, detect_dsv41, normalise_request(raw, base) (declines V4.1 Responses
  bodies), prepare_with branch; EngineRender / Dsv41Tokenize / cache budget split removed;
  token_ids_with / prepare_with keep main's signatures.
- render_probe.rs (~124 -> ~40): `dsv41_recipe_path(&str) -> bool`; spawn_probes records
  Diverged (version known, not recipe) / Unknown (no version) without probing; probe_worker
  skips the Responses probe body for V4.1.
- policy.rs: hashing gate — a DeepSeek-V4.1 target gets blocks only when its parity verdict
  is Confirmed (existing ParityRegistry); + normalise_request before variant.apply.
- token_service/mod.rs: normalise_request before variant.apply (main's ToolDump call).
- config.rs/main.rs/lib.rs/args.py/launch_rust.py: flags kept, comments compacted.
- manual: DeepSeek-V4.1 section ~25 lines, no region-cache text.

## Tests
- expected.json: ~48 cases, 1-3 lines each (case line, prompt line, ids line).
- gen.py (~996 -> ~300): request model (protocol.py exec) + recipe renderer via
  `git show 6be0d75ae0:...`; declined cases recorded without an engine render.
- dsv41_parity.rs (~255 -> ~110): text parity always, id parity with tokenizer.
- unit tests: decline rules, effort parsing, version gate, policy gate (blocks empty until
  Confirmed, empty for Diverged).

Expected: IMPLEMENTATION ~900, TESTS ~1000.
