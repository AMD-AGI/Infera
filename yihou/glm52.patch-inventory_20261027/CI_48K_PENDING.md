# Pending handoff for the next user session

Updated: **2026-12-04T21:11:55.576296+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Replacement f3b82a04 remains in main. The PP linker verdict hold suppresses chunk and cached-prefix sends before release. Inherited stubbed checks cover release and producer-event ordering, four deferred Mooncake/NIXL send cases, four event-order assertions, and 12 upstream CPU regression passes. Real transfers and frozen call-site equivalence remain open.

Tracking key: `pr45524-integrated-pp-validation`.

Next action: The deployment owner verifies pending, accepted, and failed linker verdicts, real PP dynamic-chunk transfers, GSM8K, relevant ROCm and AWQ paths, and event ordering after skipped sends on the target image before dropping the local patch.

- [Evidence](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)
- [Evidence](https://github.com/sgl-project/sglang/commit/66c52a1900e0455bc3c83227a35618eed65dcf05)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards cancelled before tests. Finish attributed the aggregate result to cancellation. The cancellation policy and integration history remain open. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage, and review history. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Base recovery, human review, #45307 overlap coordination, archival, and independent numerics remain open. GitHub reports review required with a bot approval. The wave64 thread is open and nonblocking. The historical FlashInfer graph mismatch has no established cause.

Tracking key: `pr47276-base-overlap-source`.

Next action: Reviewers assess the wave64 suggestion and coordinate #45307. The owner archives exact source, image, raw runs, and independent numerics. Keep the historical Base pass bound to e95ec5ab and the fused indexer disabled in frozen llr37.

- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142677789977)

## #47278: Historical and unrefreshed. Archived CI on merged head 9602092a includes 45 sparse-MLA and 13 disaggregation cases in matching AMD logs. Source, image, and raw artifact archival and independent numerical, layout, and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: The owner archives the candidate, parent 8d72d2ea, image, and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE, and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Human review, exact-source and raw-run archival, production Gluon dispatch, and long-context numerics remain open. Isolated speedups and short-context GSM8K retain their original source and test scope.

Tracking key: `pr47897-source-long-context`.

Next action: On allocated MI355X, compare valid logits and top-k with Aiter for unequal paired tables and lengths, late split-boundary mismatch, tails, and fallback. Trace production dispatch, compare pooled timings, and archive exact source, image, and raw runs.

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

## #47276: Current main still uses pull_request_target with commit approval and a gate digest different from the helper's audited digest. The helper's owner_requested path reads the aggregate gate result, which can be green after Skip tests. Its cooldown query still filters for pull_request. The launcher can attempt recovery from a bare run or attempt URL despite worker eligibility findings. The two blocked owned rows retain the check-suite focus parameter on their attempt links.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer re-audits event and cooldown matching, verifies bot-recorded commit approval and executed gate steps before reservation, and makes launcher recovery honor worker eligibility.

- [Evidence](https://github.com/sgl-project/sglang/blob/3f85a4d36a7c8ba06847b25a3ed042e4479e9699/.github/workflows/pr-test.yml#L180-L195)
- [Evidence](https://github.com/sgl-project/sglang/blob/3f85a4d36a7c8ba06847b25a3ed042e4479e9699/.github/workflows/pr-gate.yml#L106-L145)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)

## #47897: Attempt 1 on 8c69beb3 executed Skip tests and failed required finish. Zero functional, build, or JIT jobs ran. The fork head remains conflicted and lacks ci/run-ci-approved. It satisfies the current minimum-base directive.

Tracking key: `pr47897-current-head-base`.

Next action: Qualify and publish the local integration. An authorized maintainer then uses /approve-ci. Verify the new commit status, handler result, run or attempt, and executed Base tests.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47897: The audited KPool caller and fused-write helper remain unchanged on current main. Inherited checks placed 96 per-row inputs on paired Gluon and 97 on per-row Gluon, with grouped and persistent 96-row inputs on Aiter. Inherited coverage includes 42 upstream geometries, four paired-row cases over 64 splits each, eight caller metadata cases, and five forwarding and trimming controls. Device dispatch, tail numerics, and pooled latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On allocated MI355X, trace IndexerKPool into both Gluon launchers with fused write and separate quantization. Log grouped and persistent Aiter controls at 96 rows and rank-local DCP. For late mismatch, use 1,026 physical pages and IDs 1024 and 1025 at logical page 1024, with both rows covering the page. Compare warm pooled timings, valid logits, and top-k and record the image and Triton pin.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47309)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/commit/67d80898)
- [Evidence](https://github.com/sgl-project/sglang/commit/0a5c2c25a50e821e37a163a50e835006c84fdd08)

## #47276: Attempt 4 has 26 functional passes, including one new pass. The other newly executed B shard hit the Rust direct-route HTTP 400 and left 20 files unexecuted. Three Jobs API Server Error responses failed the B wait. A later B shard stopped at its health check and both C jobs skipped. The wait log names #42752 row I1, whose recorded incident predates this recurrence.

Tracking key: `pr47276-current-head-base`.

Next action: CI maintainers correlate the December 3 polls at 05:58, 06:00, and 06:03 UTC with the recurrence of row I1. Verify B and C execution on the approved integration after AMD settles.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046347233)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046343777)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046345970)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)

## #47276: The AMD run and check suite report queued for about 40 hours with zero visible jobs. Attempt 2 reports terminal failure and attempt 3 returns HTTP 404. In attempt 2 two MI35X jobs cancelled before tests and one failed during checkout. The historical commit query returned HTTP 422 for db2c5714. Candidate d15dd7ae now inherits pin b444319c and passes the static adapter signature check. Runner availability and device dispatch remain open.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: CI maintainers reconcile the rerun record, runner availability, and checkout ref and credential context. On allocated MI355X, record the installed monokernel pin, exercise decode and target verification with --enable-amd-monokernel and the fused indexer disabled, confirm hist_topk_paged dispatch, and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/47038843596/job/144021781874)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/pull/55141)

## #47276: Attempts 3 and 4 reproduced the proxy-specific Rust multimodal HTTP 400 on 4905a7b4. Signed candidate d15dd7ae preserves both owned patches and contains the exact corrected fixture and b444319c pin from current main. Five CPU proxy controls passed. The published head still lacks the correction and synchronization can supersede the reported AMD queue.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: After AMD becomes terminal, recheck main and the fork, publish the validated candidate with an exact lease, and obtain commit approval. Verify Base and AMD execution and record both upstream conditional Rust URL skips if the proxy condition applies.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046347233)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/pull/55141)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7369251043)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)

## #47897: Inherited evidence includes 18 passing stubbed CPU checks at 610514ba. Grouped next_n retains Aiter and eligible per-row calls select Gluon. The upstream regression uses torch.equal on valid logits. The Gluon regression uses rtol=1e-5 and atol=1e-5 and checks top-k within rounding tolerance. Bitwise device parity remains open.

Tracking key: `pr47897-next-n-integration`.

Next action: On allocated MI355X, run test/registered/amd/test_aiter_paged_mqa_logits_next_n.py at 6a7eb7f2 and 610514ba, then test/registered/amd/test_dsa_gluon_paged_mqa_logits.py at 610514ba. Capture dispatch, valid logits, and top-k. Preserve the upstream assertion and record image and compiler revisions.

- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L125)
