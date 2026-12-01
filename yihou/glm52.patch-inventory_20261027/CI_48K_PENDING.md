# Pending handoff for the next user session

Updated: **2026-12-01T12:08:43.447370+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: All three required checks still pass on 5818b0bf. Three targeted PP GSM8K reruns were rejected because the head diverges from 30e076fa. Human PD review, AWQ qualification and producer-event call-site equivalence remain open. Archived PP1 NIXL warmup stopped on duplicate FlyDSL LLVM option registration.

Tracking key: `pr45524-external-ci-review`.

Next action: The external author and PD maintainers own review. If the targeted test or fresh Base is required, the author integrates the minimum commit and obtains maintainer approval. The deployment owner qualifies AWQ and both call sites. The AMD runner owner investigates FlyDSL if PP1 NIXL coverage is required.

- [Evidence](https://github.com/sgl-project/sglang/pull/45524#issuecomment-7309879131)
- [Evidence](https://github.com/sgl-project/sglang/pull/45524/checks)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44509301536/job/135516407197)
- [Evidence](https://github.com/sgl-project/sglang/blob/5818b0bf466c965c2dc8bc5aaa48810646fea32a/python/sglang/srt/disaggregation/prefill.py#L1606)
- [Evidence](https://github.com/AMD-AGI/Infera/blob/fdbafb6065dae6d1c53936c7d2cf1f5022a514d0/deploy/docker/patches/sglang_disagg/v0522/patch_prefill_nonfinal_chunk_wait_event.py#L48)
- [Evidence](https://github.com/sgl-project/sglang/issues/21065)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards were cancelled before tests. Finish attributes the result to cancellation. Cancellation policy and integration remain open. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage and review. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: The scanner integration is published. Base execution, human review, #45307 overlap coordination, exact-source and raw-run archival, and independent numerics remain open. The bot's wave64 suggestion is nonblocking. The earlier FlashInfer graph mismatch has no established cause. The fused indexer is disabled in llr37.

Tracking key: `pr47276-base-overlap-source`.

Next action: Obtain maintainer commit approval and verify executed Base tests. Reviewers assess the wave64 suggestion and coordinate #45307. The owner archives exact source and independent numerics. Keep the historical Base pass bound to e95ec5ab.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)

## #47278: Historical and unrefreshed. Inherited Base and AMD passes on merged head 9602092a include 45 sparse-MLA and 13 disaggregation cases in matching AMD logs. Source, image and raw artifact archival and independent numerical, layout and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: The owner archives the candidate, parent 8d72d2ea, image and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/commit/5f241eb8ba6cb43b5dde2d0e57f3ab1c482202ef)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Human review, exact-source, image and raw-run archival, production Gluon dispatch and long-context numerical coverage remain open on 8c69beb3. Isolated speedups and short-context GSM8K retain their original source and test scope.

Tracking key: `pr47897-source-long-context`.

Next action: Maintainers review the published head. On allocated MI355X, compare valid logits and top-k with Aiter for unequal paired tables and lengths, late split-boundary mismatch, tails and fallback. Trace production dispatch, qualify long-context accuracy and archive exact evidence.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897/commits/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d)

## #47872: Historical and unrefreshed. Owner-paused pending redesign. Prior passing CI and numerical and source qualifications remain archived.

Tracking key: `pr47872-new-head-ci-validation`.

Next action: Resume on owner instruction. Preserve opt-in behavior, fallback and tie cases, the 32k serving regression, and exact-source and long-context limits.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42722204156/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47872/files)

## #49732: Historical and unrefreshed. Archived Base attempt 3 passed 31 functional jobs. The handoff records the November 17 merge. Integrated-image qualification remains open. Isolated configuration checks and 9763ef56 GPU evidence cover a limited module and source scope.

Tracking key: `pr49732-base-review-validation`.

Next action: Preserve yu-depend and #46918 attribution. The deployment owner qualifies the integrated image and archives exact-source numerical evidence.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/49732)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Inherited approvals and merge closed pre-merge review. The author reported A/B and cold-cache warmup. Prior checks established AST parity with the measured revision, H32/H96/H128 parent routes, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and removal of unreachable variants. ROCm/triton#985 remains a suspected cause of the gated async-copy combination. The reviewer treated compiler follow-up as nonblocking.

Tracking key: `pr47278-review-20261117`.

Next action: The owner archives source, image and per-run A/B and numerical records for exact-parent non-target and seq15 comparisons, scaled-KV, BF16 partials, DCP/LSE and repeated graph replay including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Main e0e9a7f3 uses pull_request_target and commit approval. The helper matches target runs by head, branch and fork. Its stale-gate check still pins an outdated gate digest and queries pull_request. Its owner_requested path accepts a successful gate job even when that job executed Skip tests.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer adds checks for bot commit approval, executed gate steps and checkout prerequisites before retry reservation, and updates the cooldown query to pull_request_target. This report uses check-suite-focus links on both unapproved attempts so the launcher's bare-URL fallback leaves them gated.

- [Evidence](https://github.com/sgl-project/sglang/blob/e0e9a7f39dc507bad3c11b731085889ae4c14cd2/.github/workflows/pr-test.yml#L197-L200)
- [Evidence](https://github.com/sgl-project/sglang/blob/e0e9a7f39dc507bad3c11b731085889ae4c14cd2/.github/workflows/pr-gate.yml#L137-L145)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/job/141737536997)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142524435647)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)

## #47897: Base 46446821819 attempt 1 on 8c69beb3 executed Skip tests and failed the finish assertion. Zero functional, build or JIT jobs ran. The scanner is present and the head contains the minimum commit. Separate Lint remains action_required. The guarded gfx950 dispatch keeps active recovery focused on Base.

Tracking key: `pr47897-current-head-base`.

Next action: An authorized maintainer uses /approve-ci on 8c69beb3. Verify ci/run-ci-approved, handler acceptance, a new Base attempt and executed tests. Maintainers can address Lint fork approval separately if needed.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446830252)
- [Evidence](https://github.com/sgl-project/sglang/blob/e0e9a7f39dc507bad3c11b731085889ae4c14cd2/scripts/ci/utils/slash_command_handler.py#L419-L450)

## #47897: Inherited CPU coverage exercised IndexerKPool, pooled metadata and both wrappers in eight cases. The candidate selected paired Gluon for 48 real rows padded to 52, per-row Gluon for 97, and Aiter at 129 rows or on gfx942. Prior validation on the published integration ran 13 stubbed backend cases and matched both caller ASTs. Production engagement, late-mismatch and tail numerics, and pooled latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On allocated MI355X, trace IndexerKPool into both Gluon launchers and compare warm base/head timings at observed pooled shapes with ordinary 96-row verification as an Aiter control. Use replacement page index 1024 with at least 1025 allocated pages in the late-mismatch case. Compare valid logits and top-k with Aiter, check tails and fallback, and archive source, image and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/python/sglang/kernels/ops/attention/dsa/gluon_paged_mqa_logits.py#L1890)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L155)

## #47276: Base 46613476071 attempt 1 on 4905a7b4 executed Skip tests before the check-changes job, and finish failed. The scanner absent from 783420b6 is present on 4905a7b4. Earlier CPU scanner validation remains attached to 4905a7b4.

Tracking key: `pr47276-current-head-base`.

Next action: An authorized maintainer uses /approve-ci on 4905a7b4. Verify ci/run-ci-approved, handler acceptance, a new attempt and executed Base steps including the scanner stage.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/job/141737536997)
- [Evidence](https://github.com/sgl-project/sglang/blob/4905a7b41f27f8340a87a2650ef2a0ed6c5488e9/scripts/ci/hf_repo_scan.py)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142524435647)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142524518427)

## #47276: The current AMD run on 4905a7b4 is action_required with zero jobs. The gfx950 launch signature also changed for hist_topk_paged. Inherited AMD attempt 2 on 783420b6 passed 16 functional jobs, including fabric, four JIT unit shards and one benchmark, with zero retained. Inherited CPU validation exercised the new argument, per-row variant and top-k call on 4905a7b4. Independent monokernel numerical coverage remains open.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: A maintainer checks fork-workflow approval and the watch verifies executed AMD coverage on 4905a7b4. On allocated hardware, qualify decode and target verification with --enable-amd-monokernel and the fused indexer disabled, confirm hist_topk_paged dispatch and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022715300/job/141782494836)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022715300/job/141744162109)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/blob/4905a7b41f27f8340a87a2650ef2a0ed6c5488e9/python/sglang/srt/layers/attention/dsa/dsa_indexer_hip.py)
