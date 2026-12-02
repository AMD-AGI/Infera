# Pending handoff for the next user session

Updated: **2026-12-02T15:11:29.032247+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Merged #54238 covers the same intermediate PP send and conflicts with 8c6880fd. Its inherited CPU regression passed 12 tests and its Base and AMD aggregates were cancelled. #45524 ran zero Base or AMD tests on this head and still needs commit approval and human review. A clamp can return before consuming the producer event.

Tracking key: `pr45524-external-ci-review`.

Next action: The external author and PD maintainers determine residual scope. If the PR continues, reconcile the overlap and approve the new commit, then run PP dynamic-chunk GSM8K and relevant ROCm coverage. Verify event consumption or replacement after clamping, AWQ coverage, and frozen call-site equivalence.

- [Evidence](https://github.com/sgl-project/sglang/pull/45524)
- [Evidence](https://github.com/sgl-project/sglang/pull/54238/files)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)
- [Evidence](https://github.com/sgl-project/sglang/blob/00112d6981e1494a7256324de789ad630c23eb04/python/sglang/srt/disaggregation/common/conn.py#L2709)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards were cancelled before tests. Finish attributed the result to cancellation. Cancellation policy and integration history remain open. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage, and review history. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: The scanner passed on 4905a7b4. Base, human review, #45307 overlap coordination, exact-source archival, and independent numerics remain open. The wave64 suggestion is nonblocking. The historical FlashInfer graph mismatch has no established cause. The fused indexer is disabled in frozen llr37.

Tracking key: `pr47276-base-overlap-source`.

Next action: Reviewers assess the wave64 suggestion and coordinate #45307. The owner archives source, image, raw runs, and independent numerics. Keep the historical Base pass bound to e95ec5ab.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142677789977)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)

## #47278: Historical and unrefreshed. Archived Base and AMD passes on merged head 9602092a include 45 sparse-MLA and 13 disaggregation cases in matching AMD logs. Source, image, and raw artifact archival and independent numerical, layout, and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: The owner archives the candidate, parent 8d72d2ea, image, and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE, and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/commit/5f241eb8ba6cb43b5dde2d0e57f3ab1c482202ef)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Human review, exact-source, image and raw-run archival, production Gluon dispatch, and long-context numerical coverage remain open. Isolated speedups and short-context GSM8K retain their original source and test scope.

Tracking key: `pr47897-source-long-context`.

Next action: Review the qualified integration head. On allocated MI355X, compare valid logits and top-k with Aiter for unequal paired tables and lengths, late split-boundary mismatch, tails, and fallback. Trace production dispatch, qualify long-context accuracy, and archive exact evidence.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897/commits/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d)

## #47872: Historical and unrefreshed. Owner-paused pending redesign. Prior passing CI and numerical and source qualifications remain archived.

Tracking key: `pr47872-new-head-ci-validation`.

Next action: Resume on owner instruction. Preserve opt-in behavior, fallback and tie cases, the 32k serving regression, and exact-source and long-context limits.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42722204156/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47872/files)

## #49732: Historical and unrefreshed. Archived Base attempt 3 passed 31 functional jobs before the November 17 merge. Integrated-image qualification remains open. Isolated configuration checks and 9763ef56 GPU evidence cover a limited module and source scope.

Tracking key: `pr49732-base-review-validation`.

Next action: Preserve yu-depend and #46918 attribution. The deployment owner qualifies the integrated image and archives exact-source numerical evidence.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/49732)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Archived approvals and merge closed pre-merge review. The author reported A/B and cold-cache warmup. Prior checks established AST parity with the measured revision, H32/H96/H128 parent routes, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and removal of unreachable variants. ROCm/triton#985 remains a suspected cause of the gated async-copy combination.

Tracking key: `pr47278-review-20261117`.

Next action: The owner archives source, image, and per-run records for exact-parent non-target and seq15 comparisons, scaled-KV, BF16 partials, DCP/LSE, and repeated graph replay including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Main 063b1e16 still uses pull_request_target with commit approval. The helper's cooldown audit pins a different gate digest and queries pull_request. Its owner_requested path checks the gate job conclusion, which can be successful when Skip tests executed. The launcher fallback can invoke that path.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer updates the cooldown audit and requires exact-commit approval and evidence that the gate allowed tests before reserving a retry. The owned rows use check-suite view links to keep the launcher fallback from attempting recovery on these blocked runs.

- [Evidence](https://github.com/sgl-project/sglang/blob/063b1e1688358d467db17f20170ba4f0dd9c299b/.github/workflows/pr-test.yml#L193-L196)
- [Evidence](https://github.com/sgl-project/sglang/blob/063b1e1688358d467db17f20170ba4f0dd9c299b/.github/workflows/pr-gate.yml#L120-L145)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)

## #47897: Attempt 1 on 8c69beb3 executed Skip tests and failed required finish. Zero functional, build, or JIT jobs ran. Minimum-base ancestry is satisfied, and the published head remains conflicted and unapproved.

Tracking key: `pr47897-current-head-base`.

Next action: Qualify and publish the local integration. An authorized maintainer uses /approve-ci on the resulting commit. Verify ci/run-ci-approved, handler acceptance, a new attempt, and executed Base tests.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47897: Inherited CPU coverage selected paired Gluon for 48 real rows padded to 52, per-row Gluon for 97 rows, and Aiter at 129 rows or on gfx942. This cycle confirmed the wrapper's backend choice for all 42 upstream regression geometries using stubs. Production dispatch, late mismatch and tail numerics, and pooled latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On allocated MI355X, trace IndexerKPool into both Gluon launchers and log grouped and persistent Aiter controls, including 96-row verification. Compare warm base and candidate pooled timings and include the rank-local DCP caller when qualifying DCP. Use replacement page index 1024 with at least 1025 allocated pages for late mismatch. Compare valid logits and top-k and archive exact source, image, and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/python/sglang/kernels/ops/attention/dsa/gluon_paged_mqa_logits.py#L1890)
- [Evidence](https://github.com/sgl-project/sglang/pull/47309)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47276: Attempt 2 passed 22 functional jobs, five JIT unit jobs, and three benchmarks. Five B jobs stopped before tests after jobs API polls 130–132 failed. The Rust URL test failed independently. Stage C skipped and required finish failed.

Tracking key: `pr47276-current-head-base`.

Next action: Once AMD is terminal, publish the validated Rust integration after fresh ownership and head checks. Obtain commit approval and verify new Base B and C execution. If the wait failure recurs, the CI maintainers can correlate the wait job with the December 1 17:18–17:23 UTC poll timestamps and #42752 row I1.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142718501739)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142718503344)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)

## #47276: AMD attempt 2 passed 13 functional jobs, four JIT unit jobs, and one benchmark. MI355X Stage C fetched db2c5714 and failed before testing. The old synthetic SHA returned HTTP 404 and the current merge ref points to 23526d80. The one-GPU and fabric B jobs remained queued with no runner or steps. The CPU ABI check passed on the local rebase. Independent numerics remain open.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: Follow the queued jobs and verify AMD checkout and Stage C following integration and approval. On allocated MI355X, qualify decode and target verification with --enable-amd-monokernel and the fused indexer disabled. Confirm hist_topk_paged dispatch and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276/files)

## #47276: The Rust multimodal HTTP 400 matches upstream correction a8e50640. Current main 063b1e16 contains the correction and the published head lacks it. Signed-off candidate eb6e7a8a includes it and preserves the seven-file patch. Fresh scoped lint and five proxy routing controls passed. A push would cancel active AMD attempt 2.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: After AMD finishes, verify the live branch and main and publish the validated candidate with an exact lease if applicable. Obtain maintainer approval and verify Base and AMD execution. Record the Rust URL case as skipped if the upstream proxy condition applies.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142718503344)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/attempts/2)

## #47897: Upstream #51127 introduced grouped next_n in the wrapper and IndexerKPool. Local candidate 610514ba keeps grouped layouts on Aiter and eligible per-row calls on Gluon. All 42 upstream geometry pairs exercise both backends under the gfx950 guard. The upstream regression uses torch.equal on valid logits. The Gluon regression permits rtol=1e-5 and atol=1e-5. Bitwise parity remains unverified.

Tracking key: `pr47897-next-n-integration`.

Next action: The owner or kernel reviewer runs test/registered/amd/test_aiter_paged_mqa_logits_next_n.py and test/registered/amd/test_dsa_gluon_paged_mqa_logits.py on allocated MI355X at main 6a7eb7f2 and candidate 610514ba. Capture backend selection and the first differing valid logits and top-k if present. Preserve the upstream Aiter comparison and qualify any reconciliation before publishing.

- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L54)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L117)
