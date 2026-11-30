# Pending handoff for the next user session

Updated: **2026-11-30T09:15:26.280421+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: All three required checks pass on 5818b0bf. GitHub requires human review after the bot approval. PD review and AWQ qualification remain open. The frozen result handler and PR PP chunk handler record events at different call sites. The matching AMD log records three passing PP cases before duplicate LLVM registration stopped FlyDSL during PP1 NIXL warmup. The NIXL accuracy cases did not execute.

Tracking key: `pr45524-external-ci-review`.

Next action: The external author and requested PD maintainers own human review. If fresh Base is required, the author verifies current workflow prerequisites, integrates at least 30e076fa, and obtains commit approval. The deployment owner qualifies AWQ and both producer-event call sites. The AMD runner owner can inspect FlyDSL if PP1 NIXL coverage is needed.

- [Evidence](https://github.com/sgl-project/sglang/pull/45524/checks)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44509301536/job/135516407197)
- [Evidence](https://github.com/sgl-project/sglang/blob/5818b0bf466c965c2dc8bc5aaa48810646fea32a/python/sglang/srt/disaggregation/prefill.py#L1606)
- [Evidence](https://github.com/AMD-AGI/Infera/blob/fdbafb6065dae6d1c53936c7d2cf1f5022a514d0/deploy/docker/patches/sglang_disagg/v0522/patch_prefill_nonfinal_chunk_wait_event.py#L48)
- [Evidence](https://github.com/sgl-project/sglang/pull/45524#pullrequestreview-6103684335)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards were cancelled before tests. The finish log attributes the aggregate result to cancellation. Cancellation policy and integration remain open. Scoped MI355X validation applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage, and review. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Head 783420b6 needs Base execution, human review, #45307 overlap coordination, exact-source and run archival, and independent numerical qualification. The bot's wave64 helper suggestion is nonblocking. The earlier FlashInfer graph mismatch cause remains unestablished. The fused indexer is disabled in llr37.

Tracking key: `pr47276-base-overlap-source`.

Next action: Verify Base on the published scanner integration after commit approval. Reviewers address the wave64 suggestion and coordinate #45307. The owner archives exact source and independent numerics. Keep the historical Base pass bound to e95ec5ab.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/attempts/2)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)

## #47278: Historical and unrefreshed. Inherited Base and AMD passes on merged head 9602092a include 45 sparse-MLA and 13 disaggregation cases in matching AMD logs. Source, image, and raw artifact archival and independent numerical, layout, and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: The owner archives the candidate, parent 8d72d2ea, image, and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE, and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/commit/5f241eb8ba6cb43b5dde2d0e57f3ab1c482202ef)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Review, exact-source, image and raw-run archival, production Gluon dispatch, and long-context numerical coverage remain open on d6cb51b6. Historical isolated speedups and short-context GSM8K retain their original source and test scope.

Tracking key: `pr47897-source-long-context`.

Next action: Maintainers review the head. On approved hardware, the owner and kernel reviewer archive exact-source evidence, trace production dispatch, and compare valid logits and top-k with Aiter for unequal paired tables and lengths, a late common-prefix mismatch across a split boundary, tails, and fallback. Qualify long-context accuracy separately.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897/files)
- [Evidence](https://github.com/sgl-project/sglang/blob/d6cb51b6500fb5033b5a0fb8789ebd04acee59a7/python/sglang/kernels/ops/attention/dsa/gluon_paged_mqa_logits.py#L1328)
- [Evidence](https://github.com/sgl-project/sglang/blob/d6cb51b6500fb5033b5a0fb8789ebd04acee59a7/python/sglang/srt/layers/attention/dsa/dsa_indexer.py#L1665)

## #47872: Historical and unrefreshed. Owner-paused pending redesign. Historical passing CI and source and numerical qualifications remain archived.

Tracking key: `pr47872-new-head-ci-validation`.

Next action: Resume on owner instruction. Preserve opt-in behavior, fallback and tie cases, the 32k serving regression, and exact-source and long-context limits.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42722204156/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47872/files)

## #49732: Historical and unrefreshed. Base attempt 3 passed 31 functional jobs. The copied entry carried maintainer review and integrated-image qualification. The curated handoff records a November 17 merge. Isolated configuration checks and 9763ef56 GPU evidence have narrow module and source coverage.

Tracking key: `pr49732-base-review-validation`.

Next action: Preserve yu-depend/#46918 attribution, integrated-image qualification, and exact-source numerical evidence. Reconcile the lifecycle if active tracking resumes.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/49732)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Inherited approvals and merge closed pre-merge review. The author reported A/B and cold-cache warmup. Prior checks established executable AST parity with the measured revision, parent routes for H32/H96/H128, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and removal of unreachable variants. ROCm/triton#985 remains a suspected cause of the gated async-copy combination. The reviewer treated compiler follow-up as nonblocking.

Tracking key: `pr47278-review-20261117`.

Next action: The owner archives source, image, and per-run A/B and numerical records for exact-parent non-target and seq15 comparisons, scaled-KV, BF16 partials, DCP/LSE, and repeated graph replay including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: At main 352956dc, Base requires per-commit approval and the gate searches pull_request_target history. The installed helper's owner_requested path can accept a green gate job that executed Skip tests. The stale-gate path pins an older gate digest and queries pull_request history. The launcher can select a bare attempt URL without checking approval or a known source blocker.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer checks bot approval and executed gate steps before reservation, aligns event and cooldown checks with upstream, and verifies PR-wide handler outcomes.

- [Evidence](https://github.com/sgl-project/sglang/blob/352956dc34f60d5be06cda7a2a8838034ed5b6de/.github/workflows/pr-test.yml#L199)
- [Evidence](https://github.com/sgl-project/sglang/blob/352956dc34f60d5be06cda7a2a8838034ed5b6de/.github/workflows/pr-gate.yml#L109)
- [Evidence](https://github.com/sgl-project/sglang/blob/352956dc34f60d5be06cda7a2a8838034ed5b6de/.github/workflows/pr-gate.yml#L144)
- [Evidence](https://github.com/sgl-project/sglang/blob/352956dc34f60d5be06cda7a2a8838034ed5b6de/scripts/ci/utils/slash_command_handler.py#L564)

## #47897: Base 45555280464 attempt 1 on d6cb51b6 executed Skip tests and failed the required finish assertion. Zero functional, build, or JIT jobs ran. No bot approval or worker retry reservation exists for this head. The November 24 handler on a superseded head started zero workflows. Current main checks out the PR head and calls the scanner, which is absent on d6cb51b6. The same absence blocked #47276 after approval.

Tracking key: `pr47897-current-head-base`.

Next action: After the #47276 integration, the worker confirms whether the deployed workflow still needs the scanner from the PR checkout and integrates verified upstream if needed. An authorized maintainer approves the head that will run. Verify the bot status, full rerun, and actual Base test steps.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/45555280464/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/45555280464/job/139005783735)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/45555280464/job/139005836787)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#issuecomment-7123846157)
- [Evidence](https://github.com/sgl-project/sglang/blob/352956dc34f60d5be06cda7a2a8838034ed5b6de/.github/workflows/_pr-test-check-changes.yml#L94)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/job/141737536997)

## #47897: Inherited CPU evidence. Eight cases exercised IndexerKPool, precomputed pooled metadata, the exact base and head wrappers, and the Gluon host launch selector. Base routed all four cases to Aiter. The head selected paired Gluon for 48 real rows padded to 52, per-row Gluon for 97, and Aiter at 129 rows or on gfx942. The stubs received the expected pooled lengths and tables. Both caller functions and the pooled metadata method match across 5f241eb8, d6cb51b6, and sampled main 476de359. Production engagement, late-mismatch and tail numerics, and pooled latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On approved MI355X, compare base 5f241eb8 and head d6cb51b6 at observed pooled shapes. Trace IndexerKPool to _gluon_paged_mqa_logits_fused2 or _gluon_deepgemm_fp8_paged_mqa_logits_preshuffle and record warm timings. Include representative paired and per-row shapes and ordinary 96-row verify as an Aiter control. Run the late-mismatch fixture with replacement page index 1024 and at least 1025 allocated pages. Compare valid logits and top-k with Aiter, check tails and fallback, and archive source, image, and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/blob/d6cb51b6500fb5033b5a0fb8789ebd04acee59a7/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1028)
- [Evidence](https://github.com/sgl-project/sglang/blob/d6cb51b6500fb5033b5a0fb8789ebd04acee59a7/python/sglang/srt/layers/attention/dsa/dsa_indexer.py#L1646)
- [Evidence](https://github.com/sgl-project/sglang/blob/d6cb51b6500fb5033b5a0fb8789ebd04acee59a7/python/sglang/kernels/ops/attention/dsa/gluon_paged_mqa_logits.py#L1890)
- [Evidence](https://github.com/sgl-project/sglang/blob/d6cb51b6500fb5033b5a0fb8789ebd04acee59a7/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L155)

## #47276: Bot approval let Base 46022709382 attempt 2 run setup on 783420b6. Check changes failed on missing scripts/ci/hf_repo_scan.py before any functional, build, or JIT job ran. Main contains the #53019 script. Signed candidate 4905a7b41f27f8340a87a2650ef2a0ed6c5488e9 implements the integration with both original patch diffs preserved. AMD attempt 2 was still executing on the published head.

Tracking key: `pr47276-current-head-base`.

Next action: Once AMD completes, the worker checks the live source and branch and publishes the validated rebase with an exact lease if still applicable. An authorized maintainer approves the new commit. Verify the handler and executed Base tests.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/attempts/2)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/job/141737536997)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46386232730)
- [Evidence](https://github.com/sgl-project/sglang/commit/daa0aebbbfde030e2208deb7c05a3e3d0a2fbea4)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022715300/attempts/2)

## #47276: AMD attempt 2 cleared the earlier Actions hold. One functional shard and a JIT benchmark passed. Four JIT unit shards were executing. The MI35x stage had no observed test execution. The registered MI35x class can skip on JIT build failure and does not call hist_topk_paged directly. Fused indexer and monokernel share the changed gfx950 JIT code. Fourteen inherited CPU launch-selector checks passed, and one scoped CPU ABI control passed on the local rebase.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: Verify executed MI35x cases on the published candidate. On allocated hardware, the kernel reviewer qualifies decode and target verification with --enable-amd-monokernel and the fused indexer disabled, confirms hist_topk_paged dispatch, and compares top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022715300/attempts/2)
- [Evidence](https://github.com/sgl-project/sglang/blob/783420b63715a00d7af1449325651b17878b6934/.github/workflows/pr-test-amd.yml#L565)
- [Evidence](https://github.com/sgl-project/sglang/blob/783420b63715a00d7af1449325651b17878b6934/python/sglang/srt/layers/attention/dsa/dsa_indexer_hip.py#L176)
- [Evidence](https://github.com/sgl-project/sglang/blob/783420b63715a00d7af1449325651b17878b6934/test/registered/amd/test_dsa_gfx950_fused_indexer.py#L24)
