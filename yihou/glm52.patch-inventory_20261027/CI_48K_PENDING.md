# Pending handoff for the next user session

Updated: **2026-12-05T06:09:07.128308+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Replacement f3b82a04 remains in main 48b2a5ad. Inherited checks cover release ordering, four deferred Mooncake/NIXL send cases, four event-order assertions, and 12 upstream CPU regression passes. Real transfers and frozen call-site equivalence remain open.

Tracking key: `pr45524-integrated-pp-validation`.

Next action: The deployment owner validates pending, accepted, and failed linker verdicts, dynamic-chunk transfers, GSM8K, relevant ROCm and AWQ paths, and event ordering after skipped sends on the target image.

- [Evidence](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)
- [Evidence](https://github.com/sgl-project/sglang/commit/66c52a1900e0455bc3c83227a35618eed65dcf05)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards cancelled before tests. Finish attributed the aggregate result to cancellation. Cancellation policy and integration history remain open. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage, and review history. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Base recovery, human review, #45307 overlap, archival, and independent numerics remain open. GitHub still reports review required despite bot approval. The nonblocking wave64 suggestion remains open. The historical FlashInfer graph mismatch has no established cause.

Tracking key: `pr47276-base-overlap-source`.

Next action: Reviewers assess the wave64 inclusive-sum suggestion and coordinate #45307. The owner archives exact source, image, raw runs, and independent numerics. Bind historical Base success to e95ec5ab and keep the fused indexer disabled in frozen llr37.

- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142677789977)

## #47278: Historical and unrefreshed. Archived AMD logs on merged head 9602092a cover 45 sparse-MLA and 13 disaggregation cases. Archival and independent numerical, layout, and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: The owner archives the candidate, parent 8d72d2ea, image, and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE, and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Human review, exact-source and raw-run archival, production Gluon dispatch, and long-context numerics remain open. Isolated speedups and short-context GSM8K retain their original source and test scope.

Tracking key: `pr47897-source-long-context`.

Next action: On allocated MI355X, compare valid logits and top-k with Aiter for unequal paired tables and lengths, late split-boundary mismatch, tails, and fallback. Trace production dispatch, compare pooled timings, and archive source, image, and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)

## #47872: Historical and unrefreshed. Owner-paused pending redesign. Prior passing CI and numerical and source qualifications remain archived.

Tracking key: `pr47872-new-head-ci-validation`.

Next action: Resume on owner instruction. Preserve opt-in behavior, fallback and ties, the 32k serving regression, and exact-source and long-context limits.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42722204156/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47872/files)

## #49732: Historical and unrefreshed. Archived Base attempt 3 passed 31 functional jobs before merge. Integrated-image qualification remains open. Isolated configuration checks and 9763ef56 GPU evidence cover a limited module and source scope.

Tracking key: `pr49732-base-review-validation`.

Next action: Preserve yu-depend and #46918 attribution. The deployment owner qualifies the integrated image and archives exact-source numerical evidence.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Archived approvals and merge closed pre-merge review. The author reported A/B and cold-cache warmup. Prior checks covered AST parity, H32/H96/H128 parent routes, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and removal of unreachable variants. ROCm/triton#985 remains a suspected cause of the gated async-copy combination.

Tracking key: `pr47278-review-20261117`.

Next action: Archive source, image, and per-run records for exact-parent non-target and seq15 comparisons, scaled-KV, BF16 partials, DCP/LSE, and repeated graph replay including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Main 48b2a5ad still uses pull_request_target and commit approval, and the gate digest does not match the helper’s audited digest. The helper's owner_requested path can treat a successful Skip tests gate as approving, and its cooldown query still filters for pull_request. The launcher fallback can independently retry canonical run URLs without honoring the worker’s blocker.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer re-audits event and cooldown matching, requires bot-recorded head approval and executed gate-step evidence before reservation, and makes launcher recovery honor worker eligibility.

- [Evidence](https://github.com/sgl-project/sglang/blob/48b2a5adf633d0f84c4fcc1481f5c8e001d25623/.github/workflows/pr-test.yml#L180-L195)
- [Evidence](https://github.com/sgl-project/sglang/blob/48b2a5adf633d0f84c4fcc1481f5c8e001d25623/.github/workflows/pr-gate.yml#L106-L145)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)

## #47897: Attempt 1 on 8c69beb3 executed Skip tests and failed required finish. No functional, build, or JIT jobs ran. The fork remains conflicted and lacks ci/run-ci-approved. It satisfies the live minimum-base directive.

Tracking key: `pr47897-current-head-base`.

Next action: Qualify and publish the local integration after fresh main and fork checks. An authorized maintainer uses /approve-ci on the new head. Verify its approval status, handler, and executed Base tests.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47897: The audited KPool caller and fused-write helper have identical blobs on current main and the prior snapshot. Inherited CPU controls selected paired Gluon for 96 per-row inputs, per-row Gluon for 97, and Aiter for grouped and persistent 96-row inputs. Inherited coverage includes 42 upstream geometries, four paired-row cases over 64 splits each, eight metadata cases, and five forwarding and trimming controls. Device dispatch, tail numerics, and pooled latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On allocated MI355X, trace both Gluon launchers with fused write and separate quantization, grouped and persistent Aiter controls at 96 rows, and rank-local DCP. For late mismatch use 1,026 physical pages and IDs 1024 and 1025 at logical page 1024, with both rows covering that page. Compare warm pooled timings, valid logits, and top-k and record image and Triton pin.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47309)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/commit/67d80898)
- [Evidence](https://github.com/sgl-project/sglang/commit/0a5c2c25a50e821e37a163a50e835006c84d8c9006)

## #47276: Attempt 4 has 26 functional passes, including one new pass. The Rust direct-route HTTP 400 left 20 files unexecuted. Three Jobs API errors exhausted #42806’s wait limit already in effect. The later B shard’s archived health log identifies the wait failure as its fail-fast trigger. Both C jobs skipped.

Tracking key: `pr47276-current-head-base`.

Next action: CI maintainers correlate the December 3 polls at 05:58, 06:00, and 06:03 UTC with #42752 row I1. Verify executed B and C coverage on the approved integration after AMD settles.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046347233)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046343777)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046345970)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)
- [Evidence](https://github.com/sgl-project/sglang/pull/42806)

## #47276: AMD run and suite metadata still report queued after about 49 hours. Latest jobs and check runs are empty. With filter=all, all 31 check runs match terminal attempt 2. Attempt 3 and its jobs endpoint return HTTP 404. Inherited cancellation annotations cite waits and repeated scale-set acquisition failures. The failed checkout used db2c5714, previously unresolvable in both repositories and distinct from the current synthetic merge ref. Candidate 66849805 retains the f7dbb64e pin.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: CI maintainers reconcile the accepted request with queue state, runner acquisition, and the checkout ref and credential context. On allocated MI355X, record the installed pin, exercise decode and target verification with --enable-amd-monokernel and the fused indexer disabled, confirm hist_topk_paged, and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/47038843596/job/144021781874)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/pull/55438)

## #47276: Attempts 3 and 4 reproduced the proxy-specific HTTP 400 on 4905a7b4. The published head lacks the correction. Signed local candidate 66849805 preserves both owned patches and matches the fixture and AMD dependency pin blobs on main 48b2a5ad. Five proxy controls are inherited. Both audited AMD workflows share the PR concurrency group, so a push can supersede the queue.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: After AMD is confirmed terminal, recheck main and the fork, publish with an exact lease, and obtain maintainer commit approval. Verify Base and AMD execution and record both upstream conditional Rust URL skips if the proxy condition applies.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046347233)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/pull/55438)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7369251043)
- [Evidence](https://github.com/sgl-project/sglang/blob/48b2a5adf633d0f84c4fcc1481f5c8e001d25623/.github/workflows/pr-test-amd.yml#L155-L159)

## #47897: Inherited evidence includes 18 passing stubbed CPU checks at 610514ba. Grouped next_n retains Aiter and eligible per-row calls select Gluon. The kernel blob itself matches the published head. The upstream regression uses torch.equal on valid logits. The Gluon regression uses rtol=1e-5 and atol=1e-5 and checks top-k within rounding tolerance. Bitwise device parity for the reconciled wrapper remains open.

Tracking key: `pr47897-next-n-integration`.

Next action: On allocated MI355X, run test/registered/amd/test_aiter_paged_mqa_logits_next_n.py at 6a7eb7f2 and 610514ba, then test/registered/amd/test_dsa_gluon_paged_mqa_logits.py at 610514ba. Capture dispatch, valid logits, and top-k. Preserve the upstream assertion and record image and compiler revisions.

- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L125)
