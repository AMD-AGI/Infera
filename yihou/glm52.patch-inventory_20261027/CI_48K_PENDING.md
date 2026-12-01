# Pending handoff for the next user session

Updated: **2026-12-01T06:10:56.824275+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: All three displayed required checks passed on 5818b0bf. Human PD review, AWQ qualification and equivalence of the frozen and PR producer-event call sites remain open. The matching archived AMD log records three PP passes before duplicate LLVM registration stopped FlyDSL in PP1 NIXL warmup. NIXL accuracy cases did not execute. This head lacks 30e076fa, which current CI requires for fresh Base execution.

Tracking key: `pr45524-external-ci-review`.

Next action: The external author and PD maintainers own review. If fresh Base is required, integrate the minimum commit and obtain maintainer approval. The deployment owner qualifies AWQ and both call sites. The AMD runner owner investigates FlyDSL if PP1 NIXL coverage is required.

- [Evidence](https://github.com/sgl-project/sglang/pull/45524/checks)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44509301536/job/135516407197)
- [Evidence](https://github.com/sgl-project/sglang/blob/5818b0bf466c965c2dc8bc5aaa48810646fea32a/python/sglang/srt/disaggregation/prefill.py#L1606)
- [Evidence](https://github.com/AMD-AGI/Infera/blob/fdbafb6065dae6d1c53936c7d2cf1f5022a514d0/deploy/docker/patches/sglang_disagg/v0522/patch_prefill_nonfinal_chunk_wait_event.py#L48)
- [Evidence](https://github.com/sgl-project/sglang/issues/21065)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards were cancelled before tests. The finish log attributes the result to cancellation. Cancellation policy and integration remain open. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage and review. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: Base execution, human review, #45307 overlap coordination, exact-source and raw-run archival, and independent numerics remain open. The bot's wave64 suggestion is nonblocking. The earlier FlashInfer graph mismatch has no established cause. The fused indexer is disabled in llr37.

Tracking key: `pr47276-base-overlap-source`.

Next action: Verify Base on the scanner integration after publication and commit approval. Reviewers address the wave64 suggestion and coordinate #45307. The owner archives exact source and independent numerics. Keep the historical Base pass bound to e95ec5ab.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/attempts/2)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)

## #47278: Historical and unrefreshed. Inherited Base and AMD passes on merged head 9602092a include 45 sparse-MLA and 13 disaggregation cases in matching AMD logs. Source, image and raw artifact archival and independent numerical, layout and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: The owner archives the candidate, parent 8d72d2ea, image and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/commit/5f241eb8ba6cb43b5dde2d0e57f3ab1c482202ef)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Human review, exact-source, image and raw-run archival, production Gluon dispatch and long-context numerical coverage remain open on 8c69beb3. The isolated speedups and short-context GSM8K evidence retain their original source and test scope.

Tracking key: `pr47897-source-long-context`.

Next action: Maintainers review the published head. On approved hardware, the owner and kernel reviewer compare valid logits and top-k with Aiter for unequal paired tables and lengths, a late split-boundary mismatch, tails and fallback. Trace production dispatch, qualify long-context accuracy and archive the exact evidence.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897/commits/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d)

## #47872: Historical and unrefreshed. Owner-paused pending redesign. Prior passing CI and numerical and source qualifications remain archived.

Tracking key: `pr47872-new-head-ci-validation`.

Next action: Resume on owner instruction. Preserve opt-in behavior, fallback and tie cases, the 32k serving regression, and exact-source and long-context limits.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42722204156/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47872/files)

## #49732: Historical and unrefreshed. Archived Base attempt 3 passed 31 functional jobs. The curated handoff records the November 17 merge. Integrated-image qualification remains open. Isolated configuration checks and 9763ef56 GPU evidence cover a limited module and source scope.

Tracking key: `pr49732-base-review-validation`.

Next action: Preserve yu-depend and #46918 attribution. The deployment owner qualifies the integrated image and archives exact-source numerical evidence.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/49732)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Inherited approvals and merge closed pre-merge review. The author reported A/B and cold-cache warmup. Prior checks established AST parity with the measured revision, H32/H96/H128 parent routes, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and removal of unreachable variants. ROCm/triton#985 remains a suspected cause of the gated async-copy combination. The reviewer treated compiler follow-up as nonblocking.

Tracking key: `pr47278-review-20261117`.

Next action: The owner archives source, image and per-run A/B and numerical records for exact-parent non-target and seq15 comparisons, scaled-KV, BF16 partials, DCP/LSE and repeated graph replay including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Main f76a32de still uses pull_request_target and commit approval. The helper matches target runs by head, branch and fork. Its stale-gate path pins a different digest and queries pull_request. Its owner_requested dry-run flagged the scanner-blocked attempt as eligible and would target Base and AMD Mori. The owner_requested path also trusts a green gate job even when its Skip tests step ran.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer checks the approved bot status and executed gate steps, accounts for the required scanner before retry reservation, aligns cooldown queries with pull_request_target and verifies PR-wide handler outcomes. This report retains check-suite-focus links for the two blocked attempts to prevent the launcher's bare-URL fallback from requesting retries.

- [Evidence](https://github.com/sgl-project/sglang/blob/f76a32deec505cb39ff949816fbddd880b97832f/.github/workflows/pr-test.yml#L197-L200)
- [Evidence](https://github.com/sgl-project/sglang/blob/f76a32deec505cb39ff949816fbddd880b97832f/.github/workflows/pr-gate.yml#L137-L145)
- [Evidence](https://github.com/sgl-project/sglang/blob/f76a32deec505cb39ff949816fbddd880b97832f/scripts/ci/utils/slash_command_handler.py#L419-L480)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/job/141737536997)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)

## #47897: Base 46446821819 attempt 1 on 8c69beb3 executed Skip tests and failed its finish assertion because this commit lacks approval. Zero functional, build or JIT jobs ran. The scanner is present. The separate Lint workflow reports action_required with zero jobs.

Tracking key: `pr47897-current-head-base`.

Next action: An authorized maintainer uses /approve-ci on 8c69beb3. Verify the bot status, handler, new Base attempt and actual test steps. Check whether Lint needs fork workflow approval and verify its executed result.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446830252)
- [Evidence](https://github.com/sgl-project/sglang/blob/724e23c951cf0f2280c8e0df48baee8f8c9c0212/scripts/ci/utils/slash_command_handler.py#L419-L450)

## #47897: Inherited CPU coverage exercised IndexerKPool, pooled metadata and both wrappers in eight cases. The candidate selected paired Gluon for 48 real rows padded to 52, per-row Gluon for 97, and Aiter at 129 rows or on gfx942. Prior validation on the published integration ran 13 stubbed backend cases and matched both caller ASTs. Production engagement, late-mismatch and tail numerics, and pooled latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On approved MI355X, trace IndexerKPool into both Gluon launchers and compare warm base and head timings at observed pooled shapes with ordinary 96-row verify as an Aiter control. Use replacement page index 1024 with at least 1025 allocated pages in the late-mismatch case. Compare valid logits and top-k with Aiter, check tails and fallback, and archive source, image and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/python/sglang/kernels/ops/attention/dsa/gluon_paged_mqa_logits.py#L1890)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L155)

## #47276: Approved Base attempt 2 on 783420b6 still fails before tests because scripts/ci/hf_repo_scan.py is missing. Signed integration 4905a7b4 retains both patch commits and passed fresh scanner, lint, format and CPU monokernel checks. The AMD eight-GPU fabric shard remains queued with no runner or steps. A push would cancel that run.

Tracking key: `pr47276-current-head-base`.

Next action: After AMD is terminal, verify the outcome, the live branch and head, and the scanner prerequisite. Publish the validated integration with an exact lease if applicable. Obtain maintainer approval and verify the handler and executed Base stages.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022709382/job/141737536997)
- [Evidence](https://github.com/sgl-project/sglang/commit/daa0aebbbfde030e2208deb7c05a3e3d0a2fbea4)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022715300/job/141744162109)
- [Evidence](https://github.com/sgl-project/sglang/blob/783420b63715a00d7af1449325651b17878b6934/.github/workflows/pr-test-amd.yml#L155)

## #47276: AMD attempt 2 passed 15 functional jobs, four JIT unit shards and one JIT benchmark on 783420b6. None were retained from attempt 1. The matching archived single-GPU MI35x log confirms seven fused-indexer passes without skips. The fabric shard remains queued. The seven cases leave hist_topk_paged uncovered. A CPU stub check on 4905a7b4 confirmed the required argument, per-row variant and subsequent top-k call.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: Check the terminal fabric result and verify relevant coverage on the published integration. On allocated hardware, qualify decode and target verification with --enable-amd-monokernel and the fused indexer disabled, confirm hist_topk_paged dispatch and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022715300/job/141782494836)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46022715300/job/141744162109)
- [Evidence](https://github.com/sgl-project/sglang/blob/783420b63715a00d7af1449325651b17878b6934/python/sglang/srt/layers/attention/dsa/dsa_indexer_hip.py#L176)
