# Pending handoff for the next user session

Updated: **2026-12-04T15:08:43.629165+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Replacement f3b82a04 remains in main. The audited producer-to-sender methods and connection source match the previous revision. Inherited coverage includes four deferred Mooncake/NIXL send cases, four event-order assertions, and 12 upstream CPU regression passes. Real transfers and frozen call-site equivalence remain open.

Tracking key: `pr45524-integrated-pp-validation`.

Next action: The deployment owner verifies the target image and tests PP dynamic-chunk transfers, GSM8K, relevant ROCm and AWQ paths, and event ordering after skipped sends before dropping the local patch.

- [Evidence](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)
- [Evidence](https://github.com/sgl-project/sglang/blob/6fa3c250ee2327ca18968ee6e7f326eba7daee2f/python/sglang/srt/disaggregation/common/conn.py#L790)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards cancelled before tests. Finish attributed the aggregate result to cancellation. The cancellation policy and integration history remain open. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage, and review history. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Base recovery, human review, #45307 overlap coordination, archival, and independent numerics remain open. GitHub reports review required with a bot approval. The wave64 thread remains open and nonblocking. The historical FlashInfer graph mismatch has no established cause.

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

## #47276: Main uses pull_request_target with commit approval and a gate digest different from the helper's audited digest. The helper's owner_requested path accepts the aggregate gate result, which also reports success after an executed Skip tests step. Its cooldown query filters for pull_request. The launcher can attempt recovery from a bare run or attempt URL regardless of the worker's eligibility finding.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer re-audits event and cooldown matching, verifies the bot's commit approval status and executed gate steps before reservation, and makes launcher recovery honor worker eligibility.

- [Evidence](https://github.com/sgl-project/sglang/blob/f72f263f775cbef953853f7aa722913785c928f0/.github/workflows/pr-test.yml#L180-L195)
- [Evidence](https://github.com/sgl-project/sglang/blob/f72f263f775cbef953853f7aa722913785c928f0/.github/workflows/pr-gate.yml#L106-L145)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)

## #47897: Attempt 1 on 8c69beb3 executed Skip tests and failed required finish. Zero functional, build, or JIT jobs ran. The fork head remains conflicted and lacks ci/run-ci-approved. It satisfies the minimum-base directive.

Tracking key: `pr47897-current-head-base`.

Next action: Qualify and publish the local integration. An authorized maintainer then uses /approve-ci. Verify the new commit status, handler result, run or attempt, and executed Base tests.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47897: Inherited stubbed checks placed 96 per-row inputs on paired Gluon, 97 on per-row Gluon, and grouped or persistent 96-row inputs on Aiter. Inherited coverage includes 42 upstream geometries, four paired-row cases over 64 splits each, and eight caller metadata cases. Five CPU controls passed on the audited main caller and confirmed input forwarding and trimming. Device dispatch, tail numerics, and pooled latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On allocated MI355X, trace IndexerKPool into both Gluon launchers with fused write and separate quantization. Log grouped and persistent Aiter controls at 96 rows. Compare warm pooled timings and include rank-local DCP. For late mismatch, use 1,026 physical pages and physical IDs 1024 and 1025 at logical page 1024, with both rows covering that page. Compare valid logits and top-k and record the image and Triton pin.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47309)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/commit/67d80898)
- [Evidence](https://github.com/sgl-project/sglang/commit/0a5c2c25a50e821e37a163a50e835006c84fdd08)

## #47276: Attempt 4 has 26 functional passes including one new pass. The other newly executed B shard hit the Rust direct-route HTTP 400 and left 20 files unexecuted. Three Jobs API Server Error responses failed the B wait. A later B shard stopped at its health check and both C jobs skipped. The fresh log names #42752 row I1, which is marked fixed in the incident table.

Tracking key: `pr47276-current-head-base`.

Next action: CI maintainers correlate the December 3 polls at 05:58, 06:00, and 06:03 UTC with the recurrence of row I1. Verify B and C execution on the approved integration after AMD settles.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046347233)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046343777)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046345970)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)

## #47276: The AMD run and check suite report queued more than 34 hours after the rerun update. Latest jobs and suite check runs both return zero. Attempt 2 reports completed failure and attempt 3 returns HTTP 404. A historical MI35X checkout job rejected db2c5714 before tests. Prior evidence records runner acquisition and wait failures. A fresh request for one cancelled-job log returned HTTP 404. Main still pins b444319c and the signed candidate pins 48b650ef.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: CI maintainers reconcile the rerun record, runner availability, and checkout ref and credential context. On allocated MI355X, record the installed monokernel pin, exercise decode and target verification with --enable-amd-monokernel and the fused indexer disabled, confirm hist_topk_paged dispatch, and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/47038843596/job/144021781874)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/pull/55141)

## #47276: Attempts 3 and 4 reproduced the proxy-specific Rust multimodal HTTP 400 on 4905a7b4. Signed candidate 71e1fd70 preserves both owned patches and the corrected fixture. Fresh source checks confirmed the correction in main and its absence from the tested head. Five inherited CPU proxy controls passed. Synchronization can cancel the reported AMD queue.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: After AMD is terminal, recheck main and the fork, validate the integration with the selected monokernel pin, publish with an exact lease, and obtain commit approval. Verify Base and AMD execution and record both upstream conditional Rust URL skips if the proxy condition applies.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046347233)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7369251043)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)

## #47897: Candidate 610514ba retains grouped next_n on Aiter and routes eligible per-row calls to Gluon. The upstream regression uses torch.equal on valid logits. The Gluon regression uses rtol=1e-5 and atol=1e-5 and checks top-k within rounding tolerance. Inherited CPU coverage includes grouped page tables and per-row fallbacks. Bitwise device parity remains open.

Tracking key: `pr47897-next-n-integration`.

Next action: On allocated MI355X, run test/registered/amd/test_aiter_paged_mqa_logits_next_n.py at 6a7eb7f2 and 610514ba, then test/registered/amd/test_dsa_gluon_paged_mqa_logits.py at 610514ba. Capture dispatch, valid logits, and top-k. Preserve the upstream assertion and record image and compiler revisions.

- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L125)
