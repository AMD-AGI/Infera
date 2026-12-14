# Code items: the two PD-enablement commits for a ROCm DCP decode (SGLang)

Both apply on SGLang main `fda84f80b7` + the PR #44322 merge (they are commits 10 and 11 of the local 31-commit
DCP-PD branch; mail headers stripped). Upstream drafts: #46824 (relayout) and #46826 (guard, depends on #44322 + #46824).

## sharded-draft-relayout.patch (local commit a6bdc7894d)
- What: the DCP1 -> DCP-N KV relayout treats the MTP (NextN) draft KV as a target entry when the decode stripes the
  draft like the target (ROCm DSA after #44322). Adds `dcp_draft_sharded` to the Mooncake registration info, a
  `draft_sharded` kwarg to `prepare_dcp_token_item_lens` (geometry check at page scale P instead of P x W), and sets
  `num_draft = 0` in `send_kvcache_dcp` so the draft rides the target plan rows and the same pack buffer.
  NIXL and Mori raise `NotImplementedError` on a sharded draft.
- Why: without it the prefill assumed a replicated draft and Mooncake raised
  `PD DCP draft head slicing is unsupported for pure MLA ...` (code read; the path is only reached when the prefill
  also runs EAGLE, "mode S").
- How the layout is decided: the prefill applies the decode's draft-sharding rule from the shared model config
  (`dsa_draft_shards_under_dcp`), then the geometry check against the decode's published item lengths raises
  `PD DCP source/destination KV geometry differs` if the two disagree.
- Tests: `test/registered/unit/disaggregation/test_dsa_pd_dcp.py` (new; T1/T2 fail-first on the old code).
- GPU evidence: none for this path. pdBe-r1 (eager) and pdBe-r5g (graph) passed math + passkey 8K/34K/96K, 5 requests
  each, but both ran mode N (prefill without EAGLE, 0 draft entries), which does not reach the sharded-draft code
  (runbook code read). They validate the target-latent + index-K relayout and the guard, not this commit's draft path.

## pd-guard-rocm-dcp-decode.patch (local commit 228263d116)
- What: `_dsa_dcp_overrides` no longer raises for `disaggregation_mode == "decode"` on HIP; every other PD
  combination raises "DSA DCP with PD disaggregation is supported only as a DCP1 prefill feeding a ROCm DCP decode."
- Why scoped: a DCP prefill is unneeded/unvalidated for DSA; on CUDA the replicated draft index-K rows (64 x W slots)
  do not match the prefill page; decode HiCache stays rejected by the existing check above it.
- Test: `test_pd_only_rocm_decode` in `test_dsa_dcp_backend_defaults.py`.

For a new model: port the idea, not the lines. List every KV-like entry the prefill sends (target, draft, indexer keys)
and make the relayout decide sharded vs replicated per entry, with a raise for any third geometry.
