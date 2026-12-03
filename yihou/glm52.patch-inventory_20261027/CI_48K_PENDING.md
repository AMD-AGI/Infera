# Pending handoff for the next user session

Updated: **2026-12-03T00:08:21.420396+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Merged #54238 covers the same intermediate PP send. #45524 conflicts with main, lacks commit approval, and ran zero Base or AMD tests. Inherited #54238 evidence includes 12 CPU regression passes and cancelled Base and AMD aggregates. Four fresh CPU assertions on daba845f verified producer-event retention and consumption with stubbed transfers.

Tracking key: `pr45524-external-ci-review`.

Next action: The external author and PD maintainers determine residual scope. If work continues, reconcile the overlap, approve the new commit, obtain human review, and run PP dynamic-chunk GSM8K and relevant ROCm coverage. Verify producer-event ordering after a skipped send, AWQ coverage, and frozen call-site equivalence.

- [Evidence](https://github.com/sgl-project/sglang/pull/45524)
- [Evidence](https://github.com/sgl-project/sglang/pull/54238/files)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)
- [Evidence](https://github.com/sgl-project/sglang/blob/daba845f5eafc87cba42ed19957e35476af5a5d8/python/sglang/srt/disaggregation/common/conn.py#L2726-L2762)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards cancelled before tests. Finish attributed the result to cancellation. Cancellation policy and integration history remain open. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage, and review history. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: The scanner passed on 4905a7b4. Base recovery, human review, #45307 overlap coordination, exact-source archival, and independent numerics remain open. The wave64 suggestion is nonblocking. The historical FlashInfer graph mismatch has no established cause. The fused indexer is disabled in frozen llr37.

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

## #47897: Human review, exact-source and raw-run archival, production Gluon dispatch, and long-context numerics remain open. Reported isolated speedups and short-context GSM8K retain their original source and test scope.

Tracking key: `pr47897-source-long-context`.

Next action: Review the qualified integration head. On allocated MI355X, compare valid logits and top-k with Aiter for unequal paired tables and lengths, late split-boundary mismatch, tails, and fallback. Trace production dispatch and archive exact source, image, and raw runs.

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

## #47278: Historical and unrefreshed. Archived approvals and merge closed pre-merge review. The author reported A/B and cold-cache warmup. Prior checks established AST parity, H32/H96/H128 parent routes, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and removal of unreachable variants. ROCm/triton#985 remains a suspected cause of the gated async-copy combination.

Tracking key: `pr47278-review-20261117`.

Next action: Archive source, image, and per-run records for exact-parent non-target and seq15 comparisons, scaled-KV, BF16 partials, DCP/LSE, and repeated graph replay including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Main daba845f still uses pull_request_target and commit approval. The helper pins a different gate digest, queries pull_request for cooldown, and can accept a successful gate job whose Skip tests step ran. The upstream slash handler checks approval separately.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer updates the cooldown audit, checks exact commit approval and actual gate eligibility before reserving retries, and makes launcher recovery respect worker eligibility findings. The two ineligible owned rows use check-suite view links to keep the current fallback from submitting requests.

- [Evidence](https://github.com/sgl-project/sglang/blob/daba845f5eafc87cba42ed19957e35476af5a5d8/.github/workflows/pr-test.yml#L180-L196)
- [Evidence](https://github.com/sgl-project/sglang/blob/daba845f5eafc87cba42ed19957e35476af5a5d8/.github/workflows/pr-gate.yml#L106-L145)
- [Evidence](https://github.com/sgl-project/sglang/blob/daba845f5eafc87cba42ed19957e35476af5a5d8/scripts/ci/utils/slash_command_handler.py#L545-L559)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)

## #47897: Attempt 1 on 8c69beb3 executed Skip tests and failed required finish. Zero functional, build, or JIT jobs ran. Minimum-base ancestry is satisfied. The published head is conflicted and unapproved.

Tracking key: `pr47897-current-head-base`.

Next action: Qualify and publish the local integration. After the new head has a workflow run, an authorized maintainer uses /approve-ci. Verify ci/run-ci-approved, handler acceptance, a new attempt, and executed Base tests.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47897: Inherited CPU coverage selected paired Gluon for 48 real rows padded to 52, per-row Gluon for 97 rows, and Aiter at 129 rows or on gfx942. All 42 upstream regression geometries selected the expected backend with stubs. Prior source-based checks covered four paired-row cases over 64 splits each. Production dispatch, GPU tail numerics, and pooled latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On allocated MI355X, trace IndexerKPool into both Gluon launchers and log grouped and persistent Aiter controls including 96-row verification. Compare warm pooled timings and include the rank-local DCP caller. For late mismatch use physical replacement page 1024 with at least 1025 allocated pages and a distinct page ID in the reference table. Compare valid logits and top-k and archive raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/python/sglang/kernels/ops/attention/dsa/gluon_paged_mqa_logits.py#L1890)
- [Evidence](https://github.com/sgl-project/sglang/pull/47309)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47276: Base attempt 2 passed 22 functional jobs, five JIT unit jobs, and three benchmarks. Five B jobs stopped before tests after jobs API polls 130–132 returned server errors. The Rust URL test failed independently. Stage C skipped and required finish failed.

Tracking key: `pr47276-current-head-base`.

Next action: Once AMD is terminal, publish the validated Rust integration after fresh ownership and head checks. Obtain commit approval and verify new Base B and C execution. If the wait failure recurs, CI maintainers can correlate it with the December 1 17:18–17:23 UTC poll timestamps and #42752 row I1.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142718501739)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142718503344)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)

## #47276: AMD attempt 2 passed 13 functional jobs, four JIT unit jobs, and one benchmark. Stage C failed fetching synthetic merge SHA db2c5714 before tests. A fresh shallow Git fetch now succeeds for that SHA. The current PR merge ref points to e4da22f4 with the same PR head parent. A one-GPU job was cancelled after runner acquisition failed. The fabric job remains queued with no runner or steps. Inherited CPU ABI checks passed. Independent numerics remain open.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: CI maintainers inspect the fabric queue and compare the December 2 03:03 UTC Stage C checkout failure with the successful current fetch. Follow the queued job to terminal status, then verify checkout and Stage C on the integrated commit. On allocated MI355X, qualify decode and target verification with --enable-amd-monokernel and the fused indexer disabled. Confirm hist_topk_paged dispatch and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276/files)

## #47276: The Rust multimodal HTTP 400 on 4905a7b4 matches upstream a8e50640, which current main daba845f includes and the published head lacks. Signed candidate eb6e7a8a preserves the seven-file patch and contains the same Rust fixture as current main. Its scoped lint and five proxy checks are inherited. A push would cancel the queued AMD attempt.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: After AMD finishes, verify the live branch and main and publish the validated integration with an exact lease. Obtain maintainer approval and verify Base and AMD test execution. Record both upstream Rust URL skips if the proxy condition applies.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142718503344)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/attempts/2)

## #47897: Upstream #51127 introduced grouped next_n in the wrapper and IndexerKPool. Candidate 610514ba keeps grouped layouts on Aiter and eligible per-row calls on Gluon. Inherited CPU checks covered both backends over 42 geometry pairs. The unchanged upstream test requires torch.equal on valid logits. The Gluon regression permits rtol=1e-5 and atol=1e-5 and checks top-k within rounding tolerance. Bitwise parity remains unverified.

Tracking key: `pr47897-next-n-integration`.

Next action: The owner or kernel reviewer runs test/registered/amd/test_aiter_paged_mqa_logits_next_n.py at parent 6a7eb7f2 and candidate 610514ba on allocated MI355X. Run test/registered/amd/test_dsa_gluon_paged_mqa_logits.py on the candidate, which adds that module. Capture backend selection and the first differing valid logits and top-k if present. Preserve the upstream comparison and qualify any reconciliation before publishing.

- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L54)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L117)
