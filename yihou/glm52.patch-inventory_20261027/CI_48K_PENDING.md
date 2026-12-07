# Pending handoff for the next user session

Updated: **2026-12-07T21:11:45.118407+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Historical and unrefreshed. A prior audit verified replacement f3b82a04 with four unchanged PP send and transport blobs. Stub tests and CPU HBM lender controls do not establish live transfer correctness or equivalence to the frozen call site.

Tracking key: `pr45524-integrated-pp-validation`.

Next action: The deployment owner should qualify dynamic-chunk Mooncake and NIXL, all linker verdicts, ordering after skipped sends, GSM8K, and relevant ROCm and AWQ paths. Test optional HBM lending separately if enabled.

- [Evidence](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)
- [Evidence](https://github.com/sgl-project/sglang/pull/53975)

## #46918: Historical and unrefreshed. Base ran 36 passing functional jobs and two shards cancelled before execution. Cancellation policy and integration history are unestablished. Archived MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and upstream maintainers own original coverage and integration history. Preserve attribution and the frozen workaround alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Exact-head Base and human review remain open despite bot approval. The wave64 suggestion is nonblocking, #45307 remains open, and exact-source archival and independent numerics are pending. Historical FlashInfer mismatch causality is unestablished.

Tracking key: `pr47276-base-overlap-source`.

Next action: Reviewers should assess the wave64 suggestion and coordinate #45307. Archive exact source, image, raw runs, and independent numerics. Historical Base success applies to e95ec5ab. Keep the optional fused indexer disabled in frozen llr37.

- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142677789977)

## #47278: Historical and unrefreshed. Archived AMD logs at merged head 9602092a cover 45 sparse-MLA and 13 disaggregation cases. Exact-source archival and independent numerical, layout, and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: Archive the candidate, parent 8d72d2ea, image, and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE, and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Human review, exact-source raw-run archival, production Gluon engagement, and long-context numerics remain open. Isolated speedups and short-context GSM8K retain their original source and workload scopes.

Tracking key: `pr47897-source-long-context`.

Next action: On allocated MI355X, compare valid logits and top-k with Aiter for unequal paired tables and lengths, late mismatch, tails, and fallback. Trace production dispatch, compare warm pooled timing, and archive source, image, compiler pin, and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)

## #47872: Historical and unrefreshed. The owner paused the PR pending redesign. Prior CI, numerical, and source qualifications remain archived.

Tracking key: `pr47872-new-head-ci-validation`.

Next action: Resume only on owner instruction. Preserve opt-in behavior, fallback and ties, the 32k serving regression, and exact-source and long-context limits.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42722204156/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47872/files)

## #49732: Historical and unrefreshed. Archived Base passed 31 functional jobs before merge. Integrated-image qualification is open. CPU configuration checks and MI355X evidence at 9763ef56 cover limited module and source scope.

Tracking key: `pr49732-base-review-validation`.

Next action: Preserve yu-depend and #46918 attribution. The deployment owner should qualify the integrated image and archive exact-source numerical evidence.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Human approval and merge closed pre-merge review. Inherited A/B, warmup, and AST checks cover H32/H96/H128 parent dispatch, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and unreachable variant removal. ROCm/triton#985 remains suspected for the gated async-copy combination.

Tracking key: `pr47278-review-20261117`.

Next action: Archive exact-parent non-target and seq15 comparisons and raw scaled-KV, BF16 partial, DCP/LSE, and repeated graph replay records, including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Main 7623e374 still uses pull_request_target and exact-commit approval. The helper matches current target runs by fork and branch, but its cooldown search still uses pull_request, its pinned gate digest differs, and its successful-gate check does not distinguish Skip tests from approval. Launcher recovery still has no explicit worker eligibility input. It retried the known fixture failure on December 5, and the previous cycle's launcher did not recognize the query-bearing attempt links.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer should align cooldown history with the upstream event, require exact-head approval and the executed approving path, and make launcher recovery honor explicit worker eligibility and parse attempt links.

- [Evidence](https://github.com/sgl-project/sglang/blob/7623e374c41fda7de826adc57b8f5ae558e262c4/.github/workflows/pr-test.yml#L190-L197)
- [Evidence](https://github.com/sgl-project/sglang/blob/7623e374c41fda7de826adc57b8f5ae558e262c4/.github/workflows/pr-gate.yml#L139-L144)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7440172598)

## #47897: Attempt 1 at 8c69beb3 ran no tests and failed the required finish check. The head meets minimum-base ancestry but lacks ci/run-ci-approved despite run-ci. The grouped next_n conflict is separate.

Tracking key: `pr47897-current-head-base`.

Next action: An authorized maintainer can approve the unchanged commit for diagnostic Base or approve the qualified integration after publication. Verify the exact-head status and actual Base test steps.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/issues/21065)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47897: The four audited dispatcher, fused writer, shared wrapper, and next_n regression blobs remain unchanged on main 7623e374. The fused writer supplies quantized query, scale, and weights. Inherited CPU controls do not qualify production device engagement.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: Trace both Gluon launchers on allocated MI355X under fused write and separate quantization, with grouped and persistent Aiter controls at 96 rows and rank-local DCP. For late mismatch, use at least 1,026 physical pages and map logical page 1024 to different physical pages 1024 and 1025. Compare valid logits, top-k, and warm pooled timing. Record image and Triton pin.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47309)
- [Evidence](https://github.com/sgl-project/sglang/blob/7623e374c41fda7de826adc57b8f5ae558e262c4/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1168-L1182)

## #47276: Attempt 5 retained 26 functional passes and left 20 files unexecuted in the failed shard after Rust HTTP 400. The missing artifact was recovered from cache before tests. The waiter and later shard health failure followed the functional failure. Both Stage C jobs skipped. Three earlier runner-side Jobs API poll errors remain unexplained.

Tracking key: `pr47276-current-head-base`.

Next action: Verify actual Stage B/C execution on the approved integration. If the poll error recurs, CI maintainers can correlate the December 3 polls at 05:58, 06:00, and 06:03 UTC.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719118191)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719116511)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719117447)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046343777)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)
- [Evidence](https://github.com/sgl-project/sglang/pull/42806)

## #47276: The AMD run and suite still report queued after about 112 hours. Latest jobs, checks, and pending deployments are empty. All 31 historical checks are terminal, attempt 2 failed, and the attempt-3 endpoints return HTTP 404. Attempt 2 recorded a 24-hour runner wait, a scale-set acquisition failure, and checkout rejecting an old merge SHA. The queue cause and installed Aiter revision remain unknown.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: CI maintainers should reconcile run 46613480044 and suite 126069848409 against the December 3 04:56 UTC update, runner acquisition, and checkout-ref retention. Preserve the run until terminal. On allocated MI355X, record installed Aiter and sgl-amd-mono revisions, exercise decode and target verification with --enable-amd-monokernel and the fused indexer disabled, trace hist_topk_paged, and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/47038843596/job/144021781874)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/pull/55438)
- [Evidence](https://github.com/sgl-project/sglang/blob/90602ec6bde22c343dc1a15eeee7f846815d04da/python/pyproject_other.toml#L127)

## #47276: Attempts 3–5 reproduced proxy-related HTTP 400. The fixture in merged a8e50640 matches main 7623e374 and unpublished candidate 537dfe3a, and differs from published 4905a7b4. Pinned lint, 30 focused CPU controls, and the inherited upstream TP-split regression passed on the candidate. Publishing can supersede the queued AMD run. Published Base remains red.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: When AMD is confirmed terminal, recheck main and the fork, publish the validated integration with an exact lease, and obtain exact-head maintainer approval. Verify actual Base and targeted AMD execution and count the two conditional Rust URL skips separately.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719118191)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/pull/55847)
- [Evidence](https://github.com/sgl-project/sglang/pull/55465)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/blob/7623e374c41fda7de826adc57b8f5ae558e262c4/.github/workflows/pr-test-amd.yml#L156-L160)

## #47897: A three-way preview on 7623e374 finds one grouped next_n wrapper conflict. GitHub reports the PR conflicted and the advertised merge ref uses older main ae39f659. Inherited 20 stubbed CPU cases at 610514ba retain Aiter for grouped next_n and use Gluon for eligible per-row inputs. Upstream requires torch.equal on valid logits, while the Gluon regression uses 1e-5 tolerances and rounding-aware top-k. Bitwise device parity remains open.

Tracking key: `pr47897-next-n-integration`.

Next action: On allocated MI355X, run test/registered/amd/test_aiter_paged_mqa_logits_next_n.py at 6a7eb7f2 and 610514ba, and test/registered/amd/test_dsa_gluon_paged_mqa_logits.py at 610514ba. Keep the upstream assertion and repeat applicable controls on the proposed current-main integration. Capture dispatch, valid logits, top-k, image, and compiler revisions.

- [Evidence](https://github.com/sgl-project/sglang/blob/7623e374c41fda7de826adc57b8f5ae558e262c4/python/sglang/kernels/ops/attention/dsa/paged_mqa_logits.py#L95-L137)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L125)
