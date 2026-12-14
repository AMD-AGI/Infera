# Addendum 2026-12-14: Infera #271 (DeepSeek-V4.1 chat encoder for kv-aware routing)

No GPU runs and no machines held. Code work only.

**PR:** https://github.com/AMD-AGI/Infera/pull/271, branch `dev/yihou/dsv4-reasoning-effort-render`.
- Head `bbe9d54fd`: one squashed commit on base `1a8811983`, 19 files, +2,301/-38.
- `count_271.py` counts 1,043 implementation lines and 1,258 test lines. The budget was implementation < 1,000 and tests <= 2,000.
- The implementation is 43 lines over budget because of the P2-b and P2-d fixes, which the user allowed at <= 100 lines each.

**Why:** on the 12-10/12-13 V4.1 PD runs (this packup), `infera_router_render_parity` was 0 on every worker, so kv-aware routing scored no prefix.

## What happened on 12-14

1. **Slim.** The PR was cut from the full version (backup `backup/271-full-937bcac4e`). The token region cache was removed and rare request shapes are now declined (routed on load). Plan: `slim_plan.md`.
2. **SGLang 1.0 adaptation.** Pin `5d521f0d2a` with sgl-deepseek-recipe 0.2.1. The only behavioural change found: 1.0 rejects unnamed assistant tool calls (sglang `8da0649395`). The router declines those, which is 13 production lines. Both pins render all golden cases identically. Diff notes: `sglang10_diff.md`.
3. **Review 1** (`review1_271.review.md`): all four items were addressed.
   - Effort normalization.
   - Version gate by render-probe parity.
   - Tool-schema decline.
   - Cache budget, made moot by removing the region cache.
4. **Review 2** (`review2_review.271.1.md`):
   - P1: effort precedence now follows serving_chat (client kwargs > field > server default, null kwargs modelled).
   - P2-a and P2-c: fixed.
   - P2-b: a body with `messages` plus `prompt`/`input_ids` now routes on load. The first version of this fix produced wrong ids, which was caught and fixed.
   - P2-d: a worker whose engine version changed in place is re-probed. Only a version change is detected.
5. **Squash and force-push.** Backups `backup/271-presquash-030096f0f` and `backup/271-presquash-71f784fe5`, local branches in `/var/tmp/yihou/infera_enc_20261213/infera`. Remote head verified with `ls-remote`: `bbe9d54fd`.

## Files

- `0001-pr271-bbe9d54fd.patch`: the full commit (`git format-patch`).
- `pr271_body_slim.md`: the current PR body, with the Second review and Not addressed sections.
- `count_271.py`: the line counter.
- `slim_plan.md` and `sglang10_diff.md`: working notes.
- The two review files.

## Reproduce / re-check

```bash
git clone https://github.com/AMD-AGI/Infera && cd Infera && git checkout 1a8811983
git am <this dir>/0001-pr271-bbe9d54fd.patch            # or: git fetch origin pull/271/head
cd rust/router && cargo test --locked -p infera-router  # lib 445, dsv41_parity 2, functional 51, render_probe 16
cargo clippy --all-targets -- -D warnings && cargo fmt --check
pytest tests/unit/server/test_launch_rust.py            # 40, from repo root
# goldens (needs sglang checkouts at both pins + V4.1-Flash tokenizer.json):
python tests/fixtures/dsv41_recipe/gen.py --pin 6be0d75 --sglang <sglang> --tokenizer <tokenizer.json> > a.json
python tests/fixtures/dsv41_recipe/gen.py --pin 5d521f0 --sglang <sglang> --tokenizer <tokenizer.json> --extend a.json > expected.json
python3 count_271.py   # run inside the repo checkout
```

The test counts above are from the PR body's gate run. Secrets: a `gh` login with push access to the PR branch. The V4.1-Flash tokenizer comes from HF `deepseek-ai/DeepSeek-V4.1-Flash`.

## Open

- Not run on a live V4.1 PD engine.
- Engines newer than 1.0 are guarded only by the render probe.
- V4.1 on vLLM/ATOM is routed on load.
- V4.1 `/v1/responses` → `input_tokens` returns 503.
- PR state at packup: MERGEABLE, REVIEW_REQUIRED. rust/unit/lint/dco are green; the e2e jobs are queued.
- Scratch files created by subagents under `/tmp` are left in place pending the user's decision.
