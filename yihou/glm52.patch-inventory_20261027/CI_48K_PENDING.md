# Pending handoff for the next user session

Updated: **2026-12-03T09:09:18.199189+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Merged #54238 supersedes the closed external PR and is present in main 0e2e6789. Inherited evidence includes four stubbed event-ordering assertions and 12 upstream CPU regression passes. Real-transfer and frozen call-site equivalence remain open.

Tracking key: `pr45524-integrated-pp-validation`.

Next action: The deployment owner verifies f3b82a04 in the target image and checks real PP dynamic-chunk GSM8K, ROCm and AWQ coverage, and producer-event ordering after skipped sends before removing the local patch.

- [Evidence](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards cancelled before tests. Finish attributed the aggregate result to cancellation. Cancellation policy and integration history remain open. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage, and review history. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Base recovery, human review, #45307 overlap coordination, archival, and independent numerics remain open. The wave64 suggestion remains nonblocking. The historical FlashInfer graph mismatch has no established cause.

Tracking key: `pr47276-base-overlap-source`.

Next action: Reviewers assess the wave64 suggestion and coordinate #45307. The owner archives exact source, image, raw runs, and independent numerics. Keep the historical Base pass bound to e95ec5ab and preserve the disabled fused-indexer setting for frozen llr37.

- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142677789977)

## #47278: Historical and unrefreshed. Archived CI on merged head 9602092a includes 45 sparse-MLA and 13 disaggregation cases in matching AMD logs. Source, image, and raw artifact archival and independent numerical, layout, and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: The owner archives the candidate, parent 8d72d2ea, image, and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE, and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Human review, exact-source and raw-run archival, production Gluon dispatch, and long-context numerics remain open. Reported isolated speedups and short-context GSM8K retain their original source and test scope.

Tracking key: `pr47897-source-long-context`.

Next action: Review the qualified integration. On allocated MI355X, compare valid logits and top-k with Aiter for unequal paired tables and lengths, late split-boundary mismatch, tails, and fallback. Trace production dispatch and archive exact source, image, and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)

## #47872: Historical and unrefreshed. Owner-paused pending redesign. Prior passing CI and numerical and source qualifications remain archived.

Tracking key: `pr47872-new-head-ci-validation`.

Next action: Resume on owner instruction. Preserve opt-in behavior, fallback and tie cases, the 32k serving regression, and exact-source and long-context limits.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42722204156/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47872/files)

## #49732: Historical and unrefreshed. Archived Base attempt 3 passed 31 functional jobs before merge. Integrated-image qualification remains open. Isolated configuration checks and 9763ef56 GPU evidence cover a limited module and source scope.

Tracking key: `pr49732-base-review-validation`.

Next action: Preserve yu-depend and #46918 attribution. The deployment owner qualifies the integrated image and archives exact-source numerical evidence.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Archived approvals and merge closed pre-merge review. The author reported A/B and cold-cache warmup. Prior checks established AST parity, H32/H96/H128 parent routes, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and removal of unreachable variants. ROCm/triton#985 remains a suspected cause of the gated async-copy combination.

Tracking key: `pr47278-review-20261117`.

Next action: Archive source, image, and per-run records for exact-parent non-target and seq15 comparisons, scaled-KV, BF16 partials, DCP/LSE, and repeated graph replay including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Current main uses pull_request_target and commit approval. The gate digest differs from the helper's audited digest. Its stale-gate history still queries pull_request, and the owner_requested path can accept a successful gate whose Skip tests step ran. Check-suite-focused attempt links preserve the evidence while keeping the legacy fallback from submitting retries on these blocked rows.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer updates event and cooldown matching, checks the exact approval status and executed gate steps before reserving retries, and makes the launcher honor worker eligibility findings.

- [Evidence](https://github.com/sgl-project/sglang/blob/0e2e6789b49a83004a387c22e28713e0753b43f0/.github/workflows/pr-test.yml#L189-L195)
- [Evidence](https://github.com/sgl-project/sglang/blob/0e2e6789b49a83004a387c22e28713e0753b43f0/.github/workflows/pr-gate.yml#L106-L145)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)

## #47897: Attempt 1 on 8c69beb3 executed Skip tests and failed required finish. Zero functional, build, or JIT jobs ran. Minimum-base ancestry is satisfied. The published head remains conflicted and unapproved.

Tracking key: `pr47897-current-head-base`.

Next action: Qualify and publish the local integration. An authorized maintainer then uses /approve-ci. Verify ci/run-ci-approved, handler acceptance, a new attempt, and executed Base tests.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47897: Inherited CPU coverage selected paired Gluon for 48 real rows padded to 52, per-row Gluon for 97 rows, and Aiter at 129 rows or on gfx942. Stubs selected the expected backend in all 42 upstream regression geometries. Earlier source checks covered four paired-row cases over 64 splits each. Production dispatch, GPU tail numerics, and pooled latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On allocated MI355X, trace IndexerKPool into both Gluon launchers and log grouped and persistent Aiter controls including 96-row verification. Compare warm pooled timings and include rank-local DCP. For late mismatch use replacement physical page 1024 with at least 1025 allocated pages and a distinct page ID in the reference table. Compare valid logits and top-k and archive raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47309)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47276: Attempt 4 ended red. One new B shard passed and another reproduced the Rust URL HTTP 400. Three consecutive Jobs API server errors failed the B wait, a later shard stopped at the health check, and both C jobs skipped. Main already contains the three-poll safeguard from #42806.

Tracking key: `pr47276-current-head-base`.

Next action: CI maintainers correlate the three server errors with #42752 row I1. Verify B and C execution on the approved integration after the AMD queue settles.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046347233)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046343777)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144054309670)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)

## #47276: AMD still shows queued on attempt 2 with zero latest jobs, more than four hours after the handler requested a rerun. Attempt 3 metadata returned 404. Earlier failures were a 24-hour fabric runner wait, scale-set acquisition failure, and a C-shard checkout error. The rejected SHA db2c5714 resolves via the GitHub API as the earlier merge snapshot, and the live merge ref now points to e4da22f4. The checkout failure's cause remains unconfirmed.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: CI maintainers inspect rerun creation, runner availability, and checkout of the pinned merge snapshot. On allocated MI355X, test decode and target verification with --enable-amd-monokernel and the fused indexer disabled. Confirm hist_topk_paged dispatch and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)

## #47276: Attempts 3 and 4 reproduced the proxy-specific Rust multimodal HTTP 400 on 4905a7b4. Signed local candidate 71e1fd70 preserves both owned patches and contains the current upstream fixture, including a8e50640. Five CPU proxy controls passed. The AMD rerun remains queued and a push can cancel it.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: When AMD settles, recheck main and the owned fork, publish with an exact lease, and obtain commit approval. Verify Base and AMD test execution and record both upstream Rust URL skips if the proxy condition applies.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046347233)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7369251043)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)

## #47897: Upstream #51127 introduced grouped next_n. Candidate 610514ba keeps grouped layouts on Aiter and eligible per-row calls on Gluon. Inherited CPU checks covered 42 geometries. The upstream test requires torch.equal on valid logits. The Gluon regression permits rtol=1e-5 and atol=1e-5 and checks top-k within rounding tolerance. Bitwise parity remains open.

Tracking key: `pr47897-next-n-integration`.

Next action: The owner or kernel reviewer runs test/registered/amd/test_aiter_paged_mqa_logits_next_n.py at 6a7eb7f2 and 610514ba on allocated MI355X, and test/registered/amd/test_dsa_gluon_paged_mqa_logits.py at 610514ba. Capture backend selection, valid logits, and top-k. Preserve the upstream assertion when qualifying the reconciliation.

- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L117)
