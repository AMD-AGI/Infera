# Pending handoff for the next user session

Updated: **2026-12-07T00:07:39.246377+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Replacement f3b82a04 remains in main 22a889b3 with four audited PP send and transport blobs unchanged. Inherited CPU-only HBM lender controls and upstream stub tests do not qualify live transfers or equivalence to the frozen call site.

Tracking key: `pr45524-integrated-pp-validation`.

Next action: The deployment owner should qualify dynamic-chunk Mooncake and NIXL, pending, accepted and failed linker verdicts, ordering after skipped sends, GSM8K, and relevant ROCm and AWQ paths before retiring the frozen patch. Test optional HBM lending separately if enabled.

- [Evidence](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)
- [Evidence](https://github.com/sgl-project/sglang/pull/53975)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards cancelled before execution. Cancellation policy and integration history remain unestablished. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own original coverage and integration history. Preserve attribution and the frozen workaround alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Current Base and human review remain open despite bot approval. The wave64 suggestion is nonblocking and #45307 is still open. Exact-source archival and independent numerics remain open. Historical FlashInfer mismatch causality was not established.

Tracking key: `pr47276-base-overlap-source`.

Next action: Reviewers should assess the wave64 suggestion and coordinate the overlap. Archive exact source, image, raw runs, and independent numerics. Historical Base success applies to e95ec5ab. Keep the optional fused indexer disabled in frozen llr37.

- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142677789977)

## #47278: Historical and unrefreshed. Archived AMD logs at merged head 9602092a cover 45 sparse-MLA and 13 disaggregation cases. Exact-source archival and independent numerical, layout, and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: Archive candidate, parent 8d72d2ea, image, and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE, and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Human review, raw-run archival, production Gluon engagement, and long-context numerics remain open. Isolated speedups and short-context GSM8K retain their original source and test scopes.

Tracking key: `pr47897-source-long-context`.

Next action: On allocated MI355X, compare valid logits and top-k with Aiter for unequal paired tables and lengths, late mismatch, tails, and fallback. Trace production dispatch, compare warm pooled timings, and archive source, image, compiler pin, and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)

## #47872: Historical and unrefreshed. Owner-paused pending redesign. Prior CI, numerical, and source qualifications remain archived.

Tracking key: `pr47872-new-head-ci-validation`.

Next action: Resume only on owner instruction. Preserve opt-in behavior, fallback and ties, the 32k serving regression, and exact-source and long-context limits.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42722204156/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47872/files)

## #49732: Historical and unrefreshed. Archived Base passed 31 functional jobs before merge. Integrated-image qualification remains open. Configuration checks and MI355X evidence at 9763ef56 cover limited module and source scope.

Tracking key: `pr49732-base-review-validation`.

Next action: Preserve yu-depend and #46918 attribution. The deployment owner should qualify the integrated image and archive exact-source numerical evidence.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Archived approval and merge closed pre-merge review. Inherited author A/B, warmup, and AST checks cover H32/H96/H128 parent dispatch, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and unreachable variant removal. ROCm/triton#985 remains suspected for the gated async-copy combination.

Tracking key: `pr47278-review-20261117`.

Next action: Archive exact-parent non-target and seq15 comparisons and raw scaled-KV, BF16 partial, DCP/LSE, and repeated graph replay records, including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Main 22a889b3 uses pull_request_target for Base and cooldown history, with commit approval. The helper queries pull_request for cooldown history, pins a different gate digest, and does not distinguish a successful Skip tests step from approval. The launcher fallback still lacks a worker eligibility input and retried the known fixture failure on December 5.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer should update cooldown matching, enforce exact-head approval and executed gate-step eligibility, and make launcher recovery honor an explicit worker eligibility decision.

- [Evidence](https://github.com/sgl-project/sglang/blob/22a889b3015e5f8399580ed61485b3995e2d90ad/.github/workflows/pr-test.yml#L190-L197)
- [Evidence](https://github.com/sgl-project/sglang/blob/22a889b3015e5f8399580ed61485b3995e2d90ad/.github/workflows/pr-gate.yml#L106-L145)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7440172598)

## #47897: Attempt 1 at 8c69beb3 ran no tests and failed required finish. The fork meets minimum-base ancestry but lacks ci/run-ci-approved despite run-ci and still conflicts with main.

Tracking key: `pr47897-current-head-base`.

Next action: Qualify the wrapper integration on allocated MI355X and recheck the fork before publication. An authorized maintainer should use /approve-ci on the resulting exact commit, or on the unchanged commit if diagnostic CI is needed first. Verify approval and actual Base steps.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/issues/21065)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47897: Main 22a889b3 retains the audited dispatch, fused writer, wrapper, and regression blobs. The fused writer supplies the quantized query, scale, and weights. Inherited CPU probes do not qualify device engagement.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: Trace both Gluon launchers on allocated MI355X under fused write and separate quantization, with grouped and persistent Aiter controls at 96 rows and rank-local DCP. For late mismatch, use at least 1,026 physical pages and map logical page 1024 to different physical pages 1024 and 1025. Compare warm pooled timing, valid logits, and top-k. Record the image and Triton pin.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47309)
- [Evidence](https://github.com/sgl-project/sglang/blob/22a889b3015e5f8399580ed61485b3995e2d90ad/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1168-L1182)

## #47276: Attempt 5 retained 26 functional passes and left 20 files unexecuted after Rust HTTP 400. A wait job and a shard health check failed, and both Stage C jobs skipped. The cause of three earlier runner-side Jobs API poll errors remains unconfirmed. A separate read-only attempt 4 jobs query returned HTTP 502 this cycle and succeeded on retry.

Tracking key: `pr47276-current-head-base`.

Next action: Verify Stage B/C execution on the approved integration. If the CI worker poll error recurs, maintainers can correlate the December 3 polls at 05:58, 06:00, and 06:03 UTC.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719118191)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719116511)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719117447)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046343777)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)
- [Evidence](https://github.com/sgl-project/sglang/pull/42806)

## #47276: After 91 hours, AMD run 46613480044 and suite 126069848409 still report queued with no latest jobs or checks and no pending deployment. All 31 historical checks are terminal and both attempt 3 endpoints return HTTP 404. Attempt 2 recorded runner wait and scale-set acquisition failures and checkout rejecting db2c5714. The merge ref now differs. The inherited candidate retains Aiter pin f7dbb64e.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: CI maintainers should reconcile the queue entry with runner acquisition and checkout-ref retention. Preserve the run until terminal. On allocated MI355X, record the installed pin, exercise decode and target verification with --enable-amd-monokernel and the fused indexer disabled, trace hist_topk_paged, and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/47038843596/job/144021781874)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/pull/55438)

## #47276: Attempts 3 through 5 reproduced proxy-specific HTTP 400. Published 4905a7b4 lacks the correction in main 22a889b3. Unpublished 1d626d55 on 291fbfcc retains both unchanged patches and the exact corrected fixture, with inherited scoped lint and CPU passes. None of the 54 intervening main commits touch the seven PR paths. A push can cancel the queued AMD run.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: Once AMD is confirmed terminal, recheck main and the fork, push with an exact lease, and obtain exact-head maintainer approval. Verify Base and targeted AMD execution and count the two conditional Rust URL skips separately.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719118191)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/blob/22a889b3015e5f8399580ed61485b3995e2d90ad/.github/workflows/pr-test-amd.yml#L156-L160)

## #47897: The three-way file merge against 22a889b3 reproduced the wrapper conflict. Inherited 20 stubbed CPU cases at 610514ba retain Aiter for grouped next_n and route eligible per-row inputs to Gluon. The inherited staged Gluon blob matches the published head. Upstream checks valid logits with torch.equal. The Gluon regression uses 1e-5 tolerances and rounding-aware top-k checks. Bitwise device parity remains open.

Tracking key: `pr47897-next-n-integration`.

Next action: On allocated MI355X, run test/registered/amd/test_aiter_paged_mqa_logits_next_n.py at 6a7eb7f2 and 610514ba and test/registered/amd/test_dsa_gluon_paged_mqa_logits.py at 610514ba. Keep the upstream assertion and repeat applicable controls on a current-main integration. Capture dispatch, valid logits, top-k, image, and compiler revisions.

- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L125)
