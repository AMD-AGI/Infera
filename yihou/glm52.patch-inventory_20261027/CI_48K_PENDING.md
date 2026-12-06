# Pending handoff for the next user session

Updated: **2026-12-06T06:10:33.339231+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Replacement f3b82a04 remains in main 55a0b6d1. New layer-split changes touch bootstrap and layout validation, but the audited producer-event and Mooncake transfer methods are unchanged. Inherited CPU stubs and 12 upstream passes do not qualify live transfers or frozen call-site equivalence.

Tracking key: `pr45524-integrated-pp-validation`.

Next action: The deployment owner qualifies dynamic-chunk Mooncake and NIXL transfers, pending, accepted, and failed linker verdicts, ordering after skipped sends, GSM8K, and relevant ROCm and AWQ paths before removing the frozen patch.

- [Evidence](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46784968048/job/143133153219)
- [Evidence](https://github.com/sgl-project/sglang/commit/66c52a1900e0455bc3c83227a35618eed65dcf05)
- [Evidence](https://github.com/sgl-project/sglang/pull/53724)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards cancelled before execution. Cancellation policy and integration history remain unestablished. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original coverage and integration history. Preserve attribution and the frozen workaround alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Base and human review remain open despite bot approval. The wave64 suggestion is nonblocking. #45307 overlap, exact-source archival, and independent numerics remain open. Historical FlashInfer graph mismatch causality was not established.

Tracking key: `pr47276-base-overlap-source`.

Next action: Reviewers assess the wave64 suggestion and coordinate #45307. The owner archives exact source, image, raw runs, and independent numerics. Attribute historical Base success only to e95ec5ab and keep the optional fused indexer disabled in frozen llr37.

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

Next action: Preserve yu-depend and #46918 attribution. The deployment owner qualifies the integrated image and archives exact-source numerical evidence.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Archived approval and merge closed pre-merge review. Inherited author-reported A/B, warmup, and AST checks cover H32/H96/H128 parent dispatch, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and unreachable variant removal. ROCm/triton#985 remains suspected for the gated async-copy combination.

Tracking key: `pr47278-review-20261117`.

Next action: Archive exact-parent non-target and seq15 comparisons and raw scaled-KV, BF16 partial, DCP/LSE, and repeated graph replay records, including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Main 55a0b6d1 uses pull_request_target for Base and cooldown history, with commit approval. The helper still queries pull_request for cooldown history, its audited gate digest differs, and its owner_requested gate-conclusion check does not distinguish Skip tests. The December 5 launcher fallback retried despite the known fixture integration blocker.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer should reconcile event and cooldown matching, enforce exact-head approval and gate-step eligibility, and have the launcher honor worker retry eligibility independently of the evidence URL.

- [Evidence](https://github.com/sgl-project/sglang/blob/55a0b6d1cd7b34c08e11d79f29fad50d4e6572df/.github/workflows/pr-test.yml#L180-L197)
- [Evidence](https://github.com/sgl-project/sglang/blob/55a0b6d1cd7b34c08e11d79f29fad50d4e6572df/.github/workflows/pr-gate.yml#L106-L145)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7440172598)

## #47897: Attempt 1 at 8c69beb3 skipped all tests and failed required finish. The fork meets the minimum-base directive but remains conflicted and lacks ci/run-ci-approved despite run-ci.

Tracking key: `pr47897-current-head-base`.

Next action: Qualify the wrapper integration and recheck the fork before publication. An authorized maintainer uses /approve-ci on the new head. Verify the exact-commit approval record and executed Base tests.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/issues/21065)
- [Evidence](https://github.com/sgl-project/sglang/pull/51127)

## #47897: Main 55a0b6d1 retains the audited dispatch, fused writer, and regression blobs. The grouped layout and wrapper call match structurally with 610514ba, but the current fused writer supplies the quantized query, scale, and weights. Inherited CPU probes do not qualify this device path.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: Trace both Gluon launchers on allocated MI355X under fused write and separate quantization, with grouped and persistent Aiter controls at 96 rows and rank-local DCP. For late mismatch, use at least 1,026 physical pages, with the two rows mapping logical page 1024 to physical pages 1024 and 1025. Compare warm pooled timing, valid logits, and top-k and record the image and Triton pin.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47309)
- [Evidence](https://github.com/sgl-project/sglang/blob/55a0b6d1cd7b34c08e11d79f29fad50d4e6572df/python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py#L1168-L1182)

## #47276: Attempt 5 retained 26 functional passes. Rust HTTP 400 left 20 files unexecuted. Stage B wait failed, a second B shard stopped at the health check, and both C jobs skipped. The three historical Jobs API errors did not recur and their cause remains unconfirmed.

Tracking key: `pr47276-current-head-base`.

Next action: Verify actual Stage B/C execution on the approved integration. If the Stage B Jobs API error recurs, CI maintainers can correlate the December 3 polls at 05:58, 06:00, and 06:03 UTC.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719118191)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719116511)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719117447)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/144046343777)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)
- [Evidence](https://github.com/sgl-project/sglang/pull/42806)

## #47276: About 73 hours after the accepted AMD rerun, the run and suite still report queued with no latest jobs or checks and HTTP 404 for attempt 3 jobs. Inherited annotations cite runner waits and scale-set acquisition failures. Original synthetic checkout SHA db2c5714 still returns HTTP 404 in both repositories, and the current merge ref points elsewhere. Candidate 1d626d55 retains Aiter pin f7dbb64e.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: CI maintainers should reconcile queued state, runner acquisition, and checkout ref retention. Preserve the queued run. On allocated MI355X, record the installed pin, exercise decode and target verification with --enable-amd-monokernel and the fused indexer disabled, verify hist_topk_paged dispatch, and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/47038843596/job/144021781874)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/pull/55438)

## #47276: Attempts 3 through 5 reproduced the proxy-specific HTTP 400. Published head 4905a7b4 lacks the correction on main 55a0b6d1. Unpublished 1d626d55 carries both owned patches and the corrected fixture on 291fbfcc, with inherited scoped lint and 16 CPU controls. This cycle rechecked the matching fixture and eight proxy controls. A push can cancel queued AMD.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: After AMD is confirmed terminal, recheck main and the fork, publish with an exact lease, and obtain maintainer approval for the new commit. Verify Base and targeted AMD execution and distinguish the two conditional Rust URL skips from executed passes.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719118191)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/pull/55438)
- [Evidence](https://github.com/sgl-project/sglang/blob/55a0b6d1cd7b34c08e11d79f29fad50d4e6572df/.github/workflows/pr-test-amd.yml#L156-L160)

## #47897: Inherited 20 stubbed CPU cases at 610514ba retain Aiter for grouped next_n and select Gluon for eligible per-row inputs. The staged Gluon blob matches the published head while the wrapper changes. The upstream regression uses torch.equal on valid logits. The Gluon test uses rtol=1e-5 and atol=1e-5 and compares top-k within rounding tolerance. Bitwise device parity remains open.

Tracking key: `pr47897-next-n-integration`.

Next action: On allocated MI355X, run test/registered/amd/test_aiter_paged_mqa_logits_next_n.py against 6a7eb7f2 and 610514ba and test/registered/amd/test_dsa_gluon_paged_mqa_logits.py at 610514ba. Preserve the upstream assertion and repeat applicable controls on a current-main integration. Capture dispatch, valid logits, top-k, image, and compiler revisions.

- [Evidence](https://github.com/sgl-project/sglang/pull/51127)
- [Evidence](https://github.com/sgl-project/sglang/blob/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd/test/registered/amd/test_aiter_paged_mqa_logits_next_n.py#L93)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L125)
