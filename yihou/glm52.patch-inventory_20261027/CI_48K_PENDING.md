# Pending handoff for the next user session

Updated: **2026-11-29T18:07:29.493028+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: All three required checks pass on 5818b0bf. The sglang-bot APPROVED review is new on this commit. GitHub still reports REVIEW_REQUIRED and PD review and AWQ qualification remain open. The frozen result handler and PR PP chunk handler record events at different call sites. Inherited AMD logs show three PP cases passed before duplicate LLVM registration stopped FlyDSL during PP1 NIXL warmup. The NIXL accuracy cases did not execute.

Tracking key: `pr45524-external-ci-review`.

Next action: The external author and requested PD maintainers own review. If fresh Base is needed, the author integrates 30e076fa and obtains commit approval. The deployment owner qualifies AWQ and both producer-event call sites. The AMD runner owner can inspect FlyDSL if PP1 NIXL coverage is needed.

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

## #47276: Head 783420b6 needs Base execution, review, #45307 overlap coordination, exact-source and run archival, and independent numerical qualification. The fused indexer is disabled in llr37. The cause of the historical FlashInfer graph mismatch remains unestablished.

Tracking key: `pr47276-base-overlap-source`.

Next action: Verify Base tests after commit approval. Maintainers review and coordinate #45307 overlap. The owner archives exact source and independent numerical evidence. Keep the prior Base pass bound to e95ec5ab.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44478753284/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)

## #47278: Historical and unrefreshed. Inherited Base and AMD passes on merged head 9602092a include 45 sparse-MLA and 13 disaggregation cases in matching AMD logs. Source, image, and raw artifact archival, plus independent numerical, layout, and replay coverage, remain open.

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

## #47276: Main a9a79df7 still requires commit approval and uses pull_request_target cooldown history. The helper treats a successful outer gate as sufficient on owner_requested even when Skip tests ran, pins an older gate digest and queries pull_request cooldown history. Earlier dry runs indicated false eligibility. The launcher selects bare run and attempt URLs for recovery.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer updates helper and launcher selection to check bot-recorded approval and executed gate steps before reserving, align event and cooldown queries with upstream, and verify PR-wide handler outcomes.

- [Evidence](https://github.com/sgl-project/sglang/blob/a9a79df714aafc755de797cc1290d574354c0abf/.github/workflows/pr-test.yml#L199)
- [Evidence](https://github.com/sgl-project/sglang/blob/a9a79df714aafc755de797cc1290d574354c0abf/.github/workflows/pr-gate.yml#L109)
- [Evidence](https://github.com/sgl-project/sglang/blob/a9a79df714aafc755de797cc1290d574354c0abf/.github/workflows/pr-gate.yml#L144)
- [Evidence](https://github.com/sgl-project/sglang/blob/a9a79df714aafc755de797cc1290d574354c0abf/scripts/ci/utils/run_ci_approval.py#L208)

## #47897: Base 45555280464 attempt 1 on d6cb51b6 ran Skip tests and failed the required finish assertion. The closing check found zero tests, builds, commit approvals, reservations, or later attempts. Inherited evidence records zero workflows started by the November 24 request on the superseded head.

Tracking key: `pr47897-current-head-base`.

Next action: An authorized maintainer posts /approve-ci while d6cb51b6 is current. Verify the bot status, handler's full rerun, latest attempt, and actual Base test execution.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/45555280464/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/45555280464/job/139005783735)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/45555280464/job/139005836787)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#issuecomment-7123846157)

## #47897: The pooled MI355X timings and serving trace remain open. Inherited CPU routing checks show that IndexerKPool can select paired or per-row Gluon on eligible shapes. Ordinary 16 × 6 verify selects grouped Aiter at DCP1. Ordinary preshuffled gfx950 decode and generic DCP2 verify select persistent Aiter. Inherited CPU partition arithmetic verified a 48-row fixture with table width 1024, first-pair lengths 16385 and 32769, and one shared-prefix mismatch on zero-based page 224. The workgroup-local control leaves 512 valid columns unwritten in the shorter row. A fresh 14-case CPU stub comparison matched the exact parent wrapper's Aiter arguments for fallback cases and the allocation and call ABI for eligible Gluon calls. Production dispatch, numerics, and latency remain to be measured.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: The owner and reviewer run exact base 5f241eb8 and head d6cb51b6 at observed pooled decode shapes on allocated MI355X. Trace IndexerKPool to _gluon_paged_mqa_logits_fused2 or _gluon_deepgemm_fp8_paged_mqa_logits_preshuffle, record warm timings and shape details, and keep ordinary 96-row verify as a control. Exercise the late-mismatch fixture with replacement page index 1024 and at least 1025 allocated pages. Compare valid logits and top-k with Aiter, check tails and fallback, and archive source, image, and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/blob/d6cb51b6500fb5033b5a0fb8789ebd04acee59a7/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1028)
- [Evidence](https://github.com/sgl-project/sglang/blob/d6cb51b6500fb5033b5a0fb8789ebd04acee59a7/python/sglang/srt/layers/attention/dsa/dsa_indexer.py#L1646)
- [Evidence](https://github.com/sgl-project/sglang/blob/d6cb51b6500fb5033b5a0fb8789ebd04acee59a7/python/sglang/kernels/ops/attention/dsa/gluon_paged_mqa_logits.py#L1891)
- [Evidence](https://github.com/sgl-project/sglang/blob/d6cb51b6500fb5033b5a0fb8789ebd04acee59a7/python/sglang/kernels/ops/attention/dsa/gluon_paged_mqa_logits.py#L1328)

## #47276: Base 46022709382 attempt 1 on 783420b6 ran Skip tests and failed the required finish assertion. The closing check found zero tests, builds, commit approvals, reservations, or later attempts. AMD Actions approval is separate.

Tracking key: `pr47276-current-head-base`.

Next action: An authorized maintainer posts /approve-ci while 783420b6 is current. Verify the bot status, handler's full rerun, latest attempt, and actual Base test execution.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/job/140586203268)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/job/140586275436)

## #47276: The monokernel and fused indexer share the changed gfx950 JIT logits and top-k code. Fourteen inherited isolated CPU launch-selector checks passed on 783420b6. AMD attempt 1 still requires Actions approval and has zero jobs. The registered MI35x class can skip on JIT build failure and does not call hist_topk_paged directly.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: The AMD maintainer clears Actions approval and checks MI35x logs for executed gfx950 cases. The kernel reviewer qualifies decode and target verification with --enable-amd-monokernel and the fused indexer disabled on approved hardware, confirms hist_topk_paged dispatch, and compares top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022715300/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/blob/783420b63715a00d7af1449325651b17878b6934/.github/workflows/pr-test-amd.yml#L565)
- [Evidence](https://github.com/sgl-project/sglang/blob/783420b63715a00d7af1449325651b17878b6934/python/sglang/srt/layers/attention/dsa/dsa_indexer_hip.py#L176)
- [Evidence](https://github.com/sgl-project/sglang/blob/783420b63715a00d7af1449325651b17878b6934/test/registered/amd/test_dsa_gfx950_fused_indexer.py#L24)
