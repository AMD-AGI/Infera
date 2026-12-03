# Pending handoff for the next user session

Updated: **2026-12-03T06:15:26.982592+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Merged #54238 supersedes the closed external PR and is present in fetched main. Inherited evidence includes four stubbed event-ordering assertions and 12 upstream CPU regression passes. Real-transfer and frozen call-site equivalence remain unverified.

Tracking key: `pr45524-integrated-pp-validation`.

Next action: The deployment owner confirms the new image includes f3b82a04 and checks PP dynamic-chunk GSM8K, ROCm and AWQ coverage, and producer-event ordering after skipped sends on real transfers before removing the local patch.

- [Evidence](https://github.com/sgl-project/sglang/pull/45524#issuecomment-7364803181)
- [Evidence](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards cancelled before tests. Finish attributed the result to cancellation. Cancellation policy and integration history remain open. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage, and review history. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Base recovery, human review, #45307 overlap coordination, exact-source archival, and independent numerics remain open. The wave64 suggestion remains nonblocking. The historical FlashInfer graph mismatch has no established cause. The fused indexer is disabled in frozen llr37.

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

## #47276: Main e3a4c973 uses pull_request_target and commit approval. Its gate digest differs from the helper's audited digest. The helper still queries pull_request cooldown history and can accept a successful gate job whose Skip tests step ran. The upstream slash handler checks commit approval separately.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer updates cooldown history matching and checks exact commit approval and executed gate steps before reserving retries. The launcher should honor worker eligibility findings. The blocked or active owned rows use attempt links with check-suite focus, which the legacy fallback does not parse as retry targets.

- [Evidence](https://github.com/sgl-project/sglang/blob/e3a4c97342cdd4c28415f897cea99bf9d5d042c7/.github/workflows/pr-test.yml#L189-L195)
- [Evidence](https://github.com/sgl-project/sglang/blob/e3a4c97342cdd4c28415f897cea99bf9d5d042c7/.github/workflows/pr-gate.yml#L106-L145)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)

## #47897: Attempt 1 on 8c69beb3 executed Skip tests and failed required finish. Zero functional, build, or JIT jobs ran. Minimum-base ancestry is satisfied. The published head remains conflicted and unapproved.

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

## #47276: Base attempt 3 added three B passes, reproduced the Rust HTTP 400, and stopped two B shards before tests. Attempt 4 retained 25 functional passes, five JIT unit passes, and three benchmark passes. Two new B tests were running. Jobs API polls at 05:58:20, 06:00:40, and 06:03:01 UTC returned server errors. The B wait failed, a third B shard stopped at the health check, and Stage C skipped.

Tracking key: `pr47276-current-head-base`.

Next action: Follow the active attempt. After publishing the approved integration, verify actual B and C execution. CI maintainers can correlate the Jobs API errors with #42752 row I1.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144022008922)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046343777)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046345970)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)

## #47276: AMD attempt 2 ended in failure. The fabric job was cancelled before assignment and GitHub annotated a runner-wait timeout. The one-GPU job was also cancelled before tests. The MI355X C shard failed fetching db2c5714 before tests, although an inherited shallow-fetch probe retrieved that SHA. The handler requested an AMD rerun and the run API shows queued with no latest job objects. The CPU monokernel check passed with stubs. Independent numerical coverage remains open.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: CI maintainers inspect runner availability and the queued rerun, then compare the Stage C checkout failure with the successful fetch. On allocated MI355X, qualify decode and target verification with --enable-amd-monokernel and the fused indexer disabled. Confirm hist_topk_paged dispatch and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/47038843596)

## #47276: Attempt 3 reproduced the proxy-specific Rust multimodal HTTP 400 on 4905a7b4. Upstream a8e50640 is missing from that head. Signed local candidate 71e1fd70 preserves both published patches and contains main's Rust fixture unchanged. Five CPU proxy controls and scoped lint passed. Base is active and the AMD rerun is queued.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: After both runs settle, recheck main and the fork, publish the validated integration with an exact lease, and obtain commit approval. Verify Base and AMD test execution and record both upstream Rust URL skips if the proxy condition applies.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144022008922)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7369251043)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)

## #47897: Upstream #51127 introduced grouped next_n in the wrapper and IndexerKPool. Candidate 610514ba keeps grouped layouts on Aiter and eligible per-row calls on Gluon. Inherited CPU checks covered both backends over 42 geometry pairs. The unchanged upstream test requires torch.equal on valid logits. The Gluon regression permits rtol=1e-5 and atol=1e-5 and checks top-k within rounding tolerance. Bitwise parity remains unverified.

Tracking key: `pr47897-next-n-integration`.

Next action: The owner or kernel reviewer runs test/registered/amd/test_aiter_paged_mqa_logits_next_n.py at parent 6a7eb7f2 and candidate 610514ba on allocated MI355X. Run test/registered/amd/test_dsa_gluon_paged_mqa_logits.py on the candidate. Capture backend selection and the first differing valid logits and top-k if present. Preserve the upstream comparison and qualify any reconciliation before publishing.

- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L54)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L117)
