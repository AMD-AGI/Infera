# Pending handoff for the next user session

Updated: **2026-12-05T18:08:47.006260+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Replacement f3b82a04 remains in main 4d2b0aea and the PP event handoff is intact. Inherited CPU evidence covers release ordering, four deferred Mooncake/NIXL cases, four event-order assertions, and 12 upstream passes. Real transfers and frozen call-site equivalence remain open.

Tracking key: `pr45524-integrated-pp-validation`.

Next action: The deployment owner qualifies dynamic-chunk transfers, pending, accepted, and failed linker verdicts, ordering after skipped sends, GSM8K, and relevant ROCm and AWQ paths on the target image before dropping the local patch.

- [Evidence](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)
- [Evidence](https://github.com/sgl-project/sglang/commit/66c52a1900e0455bc3c83227a35618eed65dcf05)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards cancelled before execution. Cancellation policy and integration history are not established. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own original coverage and integration history. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Base recovery and human review remain open despite bot approval. The inherited wave64 recurrence comparison informs the nonblocking review suggestion but does not validate a kernel change. #45307 overlap, archival, and independent numerics remain open. Historical FlashInfer graph mismatch causality was not established.

Tracking key: `pr47276-base-overlap-source`.

Next action: Reviewers assess the wave64 suggestion and coordinate #45307. The owner archives exact source, image, raw runs, and independent numerics. Bind historical Base success to e95ec5ab and keep the fused indexer disabled in frozen llr37.

- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142677789977)

## #47278: Historical and unrefreshed. Archived AMD logs at merged head 9602092a cover 45 sparse-MLA and 13 disaggregation cases. Archival and independent numerical, layout, and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: The owner archives candidate, parent 8d72d2ea, image, and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE, and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Human review, exact-source and raw-run archival, production Gluon dispatch, and long-context numerics remain open. Isolated speedups and short-context GSM8K retain their original source and test scope.

Tracking key: `pr47897-source-long-context`.

Next action: On allocated MI355X, compare valid logits and top-k with Aiter for unequal paired tables and lengths, late mismatch, tails, and fallback. Trace dispatch, compare warm pooled timings, and archive source, image, and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)

## #47872: Historical and unrefreshed. Owner-paused pending redesign. Prior CI and numerical and source qualifications remain archived.

Tracking key: `pr47872-new-head-ci-validation`.

Next action: Resume on owner instruction. Preserve opt-in behavior, fallback and ties, the 32k serving regression, and exact-source and long-context limits.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42722204156/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47872/files)

## #49732: Historical and unrefreshed. Archived Base passed 31 functional jobs before merge. Integrated-image qualification remains open. Configuration checks and MI355X evidence at 9763ef56 cover limited module and source scope.

Tracking key: `pr49732-base-review-validation`.

Next action: Preserve yu-depend and #46918 attribution. The deployment owner qualifies the integrated image and archives exact-source numerical evidence.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Archived approval and merge closed pre-merge review. Author-reported A/B and cold-cache warmup and prior AST checks cover H32/H96/H128 parent dispatch, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and unreachable variant removal. ROCm/triton#985 remains suspected for the gated async-copy combination.

Tracking key: `pr47278-review-20261117`.

Next action: Archive source, image, and per-run records for exact-parent non-target and seq15 comparisons, scaled-KV, BF16 partials, DCP/LSE, and repeated graph replay including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Main still uses pull_request_target and commit approval. The gate digest differs from the helper's audited digest, and the cooldown lookup still uses pull_request. The helper's owner_requested branch checks gate success without checking whether Skip tests ran. The prior launcher fallback posted a recovery request despite the worker's verified fixture-integration blocker.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer re-audits event and cooldown matching, verifies bot-recorded exact-head approval and an approving gate path before reservation, and gives the launcher an explicit way to honor worker retry eligibility independently of the evidence URL.

- [Evidence](https://github.com/sgl-project/sglang/blob/4d2b0aea4af1b3d2b7e90c10a46c6e07382c3a4d/.github/workflows/pr-test.yml#L180-L195)
- [Evidence](https://github.com/sgl-project/sglang/blob/4d2b0aea4af1b3d2b7e90c10a46c6e07382c3a4d/.github/workflows/pr-gate.yml#L106-L145)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7440172598)

## #47897: Attempt 1 at 8c69beb3 skipped tests and failed required finish. The fork remains conflicted and lacks ci/run-ci-approved, but meets the current minimum-base directive.

Tracking key: `pr47897-current-head-base`.

Next action: Qualify the wrapper integration, then recheck main and the fork before publishing. An authorized maintainer uses /approve-ci on the new head. Verify the approval record and executed Base.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47897: Main 4d2b0aea retains the audited KPool and fused-write blobs. Inherited CPU controls selected paired Gluon at 96 per-row inputs, per-row Gluon at 97, and Aiter at 96 grouped or persistent inputs. Inherited coverage includes 42 geometries, four paired-row cases across 64 splits, eight metadata cases, and five forwarding and trimming controls. Device dispatch, tail numerics, and latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On allocated MI355X, trace both Gluon launchers under fused write and separate quantization, grouped and persistent Aiter controls at 96 rows, and rank-local DCP. For late mismatch use 1,026 physical pages with IDs 1024 and 1025 at logical page 1024, covered by both rows. Compare warm pooled timing, valid logits, and top-k. Record image and Triton pin.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47309)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47276: Attempt 5 retained all 26 functional passes from attempt 4. The Rust HTTP 400 again left 20 files unexecuted. The Stage B wait failed on this shard, another B shard stopped before tests at the health check, and both C jobs skipped. Attempt 4's three consecutive Jobs API errors did not recur in attempt 5, but their cause remains unconfirmed.

Tracking key: `pr47276-current-head-base`.

Next action: Verify executed B/C coverage on the approved integration. CI maintainers can correlate the historical December 3 polls at 05:58, 06:00, and 06:03 UTC if the Stage B Jobs API failure recurs.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719118191)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719116511)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719117447)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046343777)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)
- [Evidence](https://github.com/sgl-project/sglang/pull/42806)

## #47276: The AMD run and suite still show queued after 61 hours. Latest jobs and checks are empty, all 31 visible checks match terminal attempt 2, and attempt 3 endpoints return HTTP 404. Inherited cancellation annotations cite waits and scale-set acquisition failures. Failed checkout used db2c5714, previously unresolvable in either repository and distinct from the synthetic merge ref. Candidate a07624d retains pin f7dbb64e.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: CI maintainers reconcile the accepted request with the queue, runner acquisition, checkout ref, and credentials. On allocated MI355X, record the installed pin, exercise decode and target verification with --enable-amd-monokernel and the fused indexer disabled, confirm hist_topk_paged, and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/47038843596/job/144021781874)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/pull/55438)

## #47276: Attempts 3 through 5 reproduced the proxy-specific HTTP 400. Attempt 5 checked out the exact published head, which still lacks the upstream fix. Unpublished a07624d preserves both patches on current main, where the corrected fixture and AMD pin match. Scoped lint and eight proxy and eight launch-selection controls passed again. A push could supersede queued AMD work.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: Once AMD is confirmed terminal, recheck main and the fork, publish with an exact lease, and obtain authorized commit approval. Verify Base and AMD execution and record both conditional Rust URL skips if the proxy condition applies.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719118191)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/pull/55438)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7369251043)
- [Evidence](https://github.com/sgl-project/sglang/blob/4d2b0aea4af1b3d2b7e90c10a46c6e07382c3a4d/.github/workflows/pr-test-amd.yml#L155-L159)

## #47897: Eighteen stubbed CPU cases passed again at 610514ba. Grouped next_n retains Aiter and eligible per-row geometry selects Gluon. The Gluon kernel blob matches the published head, while the wrapper changes. The upstream test uses torch.equal on valid logits. The Gluon test uses rtol=1e-5 and atol=1e-5 and checks top-k within rounding tolerance. Bitwise device parity remains open.

Tracking key: `pr47897-next-n-integration`.

Next action: On allocated MI355X, run test/registered/amd/test_aiter_paged_mqa_logits_next_n.py at 6a7eb7f2 and 610514ba, then test/registered/amd/test_dsa_gluon_paged_mqa_logits.py at 610514ba. Capture dispatch, valid logits, and top-k. Preserve the upstream assertion and record image and compiler revisions.

- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L125)
