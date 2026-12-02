# Pending handoff for the next user session

Updated: **2026-12-02T06:15:16.772192+00:00**.

These items remain open until supported by resolution evidence or an explicit exclusion under the [CI scope policy](CI_SCOPE_POLICY.md). Reporting them to the user does not resolve them; scope exclusion is not test success.

## #45524: Base skipped tests pending commit approval on 8c6880fd and AMD has zero jobs. The archived CPU check showed that a clamped send can leave the producer event pending. Source tracing shows that CommonKVSender clears it and attaches it to the next accepted transfer. Whether that event orders the right producer on all affected paths remains open, alongside human PD review, AWQ and frozen/upstream call-site equivalence. The PP1 NIXL duplicate LLVM option belongs to the previous head.

Tracking key: `pr45524-external-ci-review`.

Next action: An authorized maintainer approves the commit and requests the targeted PP dynamic-chunk GSM8K test. The external author and PD reviewers verify event replacement or consumption on the next nonempty or final send after clamping. The deployment owner qualifies AWQ and compares the frozen call site. The AMD runner owner investigates FlyDSL if PP1 NIXL coverage is required.

- [Evidence](https://github.com/sgl-project/sglang/pull/45524#issuecomment-7331767347)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46786809712/job/143138843311)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c6880fd78c8364756e3051004cf5ea8d1a44784/python/sglang/srt/disaggregation/prefill.py#L1986)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c6880fd78c8364756e3051004cf5ea8d1a44784/python/sglang/srt/disaggregation/common/conn.py#L2708)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44509301536/job/135516407197)
- [Evidence](https://github.com/AMD-AGI/Infera/blob/fdbafb6065dae6d1c53936c7d2cf1f5022a514d0/deploy/docker/patches/sglang_disagg/v0522/patch_prefill_nonfinal_chunk_wait_event.py#L48)

## #46918: Historical and unrefreshed. Base passed 36 functional jobs and two shards were cancelled before tests. Finish attributed the result to cancellation. Cancellation policy and integration remain open. Scoped MI355X evidence applies to 9763ef56.

Tracking key: `pr46918-external-ci-integration`.

Next action: External author yu-depend and maintainers own the original conflict, coverage and review. Preserve the frozen workaround and attribution alongside #49732.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/41467734403/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918/files)

## #47276: The scanner passed on 4905a7b4 and Base remains incomplete. Human review, #45307 overlap coordination, exact-source archival and independent numerics remain open. The wave64 suggestion is nonblocking. The earlier FlashInfer graph mismatch has no established cause. The fused indexer is disabled in frozen llr37.

Tracking key: `pr47276-base-overlap-source`.

Next action: Reviewers assess the wave64 suggestion and coordinate #45307. The owner archives source, image, raw runs and independent numerics. Keep the historical Base pass bound to e95ec5ab.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142677789977)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838)
- [Evidence](https://github.com/sgl-project/sglang/pull/45307)

## #47278: Historical and unrefreshed. Archived Base and AMD passes on merged head 9602092a include 45 sparse-MLA and 13 disaggregation cases in matching AMD logs. Source, image and raw artifact archival and independent numerical, layout and replay coverage remain open.

Tracking key: `pr47278-amd-validation-source`.

Next action: The owner archives the candidate, parent 8d72d2ea, image and raw runs. Retain BF16 partials, seq15 and non-target comparisons, scaled-KV, DCP/LSE and graph replay.

- [Evidence](https://github.com/sgl-project/sglang/commit/5f241eb8ba6cb43b5dde2d0e57f3ab1c482202ef)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473623/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/44765473872/job/136428385564)

## #47897: Human review, exact-source, image and raw-run archival, production Gluon dispatch and long-context numerical coverage remain open on 8c69beb3. Isolated speedups and short-context GSM8K retain their original source and test scope.

Tracking key: `pr47897-source-long-context`.

Next action: Maintainers review the published head. On allocated MI355X, compare valid logits and top-k with Aiter for unequal paired tables and lengths, late split-boundary mismatch, tails and fallback. Trace production dispatch, qualify long-context accuracy and archive exact evidence.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897/files)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/pull/47897/commits/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d)

## #47872: Historical and unrefreshed. Owner-paused pending redesign. Prior passing CI and numerical and source qualifications remain archived.

Tracking key: `pr47872-new-head-ci-validation`.

Next action: Resume on owner instruction. Preserve opt-in behavior, fallback and tie cases, the 32k serving regression, and exact-source and long-context limits.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42722204156/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/pull/47872/files)

## #49732: Historical and unrefreshed. Archived Base attempt 3 passed 31 functional jobs. The handoff records the November 17 merge. Integrated-image qualification remains open. Isolated configuration checks and 9763ef56 GPU evidence cover a limited module and source scope.

Tracking key: `pr49732-base-review-validation`.

Next action: Preserve yu-depend and #46918 attribution. The deployment owner qualifies the integrated image and archives exact-source numerical evidence.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/42974439450/attempts/3)
- [Evidence](https://github.com/sgl-project/sglang/pull/49732)
- [Evidence](https://github.com/sgl-project/sglang/pull/46918)

## #47278: Historical and unrefreshed. Archived approvals and merge closed pre-merge review. The author reported A/B and cold-cache warmup. Prior checks established AST parity with the measured revision, H32/H96/H128 parent routes, H64 fallback at seq15, 16 splits at seq16 and two at seq128 on 256 CUs, and removal of unreachable variants. ROCm/triton#985 remains a suspected cause of the gated async-copy combination. Compiler follow-up was nonblocking.

Tracking key: `pr47278-review-20261117`.

Next action: The owner archives source, image and per-run records for exact-parent non-target and seq15 comparisons, scaled-KV, BF16 partials, DCP/LSE and repeated graph replay including heads 48–63.

- [Evidence](https://github.com/sgl-project/sglang/pull/47278#pullrequestreview-6052268784)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-6947249189)
- [Evidence](https://github.com/sgl-project/sglang/pull/47278#issuecomment-7043695032)
- [Evidence](https://github.com/ROCm/triton/issues/985#issuecomment-6617640183)

## #47276: Main still uses pull_request_target and commit approval. The helper matches these runs by head, branch and fork, but the cooldown audit pins an older gate digest and queries pull_request. Its owner_requested path checks the gate conclusion, which is successful even when Skip tests executed. The launcher's fallback can invoke that path on a blocked Base run.

Tracking key: `pr47276-stale-gate-policy-drift`.

Next action: The automation maintainer updates the cooldown audit and requires commit approval and executed gate evidence before retry reservation. The two held owned runs use check-suite view URLs so the fallback parser leaves them alone. Their canonical attempt links are in the evidence arrays.

- [Evidence](https://github.com/sgl-project/sglang/blob/f4bc73510f03130775b14122f7377037a6152139/.github/workflows/pr-test.yml#L193-L196)
- [Evidence](https://github.com/sgl-project/sglang/blob/f4bc73510f03130775b14122f7377037a6152139/.github/workflows/pr-gate.yml#L120-L145)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)

## #47897: Attempt 1 on 8c69beb3 executed Skip tests and failed the required finish assertion. Zero functional, build or JIT jobs ran. Minimum-base ancestry is satisfied. The earlier fork-lint authorization record remains outside Base recovery scope.

Tracking key: `pr47897-current-head-base`.

Next action: An authorized maintainer uses /approve-ci on 8c69beb3. Verify ci/run-ci-approved, handler acceptance, a new Base attempt and executed tests.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/attempts/1)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946474185)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46446830252)

## #47897: Inherited CPU coverage exercised IndexerKPool, pooled metadata and both wrappers in eight cases. The candidate selected paired Gluon for 48 real rows padded to 52, per-row Gluon for 97, and Aiter at 129 rows or on gfx942. Prior integration validation ran 13 stubbed backend cases and matched both caller ASTs. Production engagement, late-mismatch and tail numerics, and pooled latency remain open.

Tracking key: `pr47897-current-main-dispatch-engagement`.

Next action: On allocated MI355X, trace IndexerKPool into both Gluon launchers and compare warm base and head timings at observed pooled shapes with 96-row verification as an Aiter control. Use replacement page index 1024 with at least 1025 allocated pages in the late-mismatch case. Compare valid logits and top-k with Aiter, check tails and fallback, and archive exact source, image and raw runs.

- [Evidence](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/python/sglang/kernels/ops/attention/dsa/gluon_paged_mqa_logits.py#L1890)
- [Evidence](https://github.com/sgl-project/sglang/blob/8c69beb3b8557a01c4b204d3d5495bc11ade5d4d/test/registered/amd/test_dsa_gluon_paged_mqa_logits.py#L155)

## #47276: Attempt 2 on 4905a7b4 passed 22 functional jobs, five JIT unit jobs and three benchmarks. Five B jobs stopped before tests after the jobs API failed three consecutive polls. The Rust URL test failed independently. Stage C skipped and finish failed. Main retains the existing bounded wait-action polling. The Rust correction is present in validated local candidate 809c0df4.

Tracking key: `pr47276-current-head-base`.

Next action: Once AMD is terminal and fresh identity and head checks permit, publish the validated integration and obtain commit approval. Verify new B and C execution. If the wait failure recurs, give upstream CI maintainers the job and poll timestamps against #42752 row I1.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142718501739)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142718503344)
- [Evidence](https://github.com/sgl-project/sglang/issues/42752)
- [Evidence](https://github.com/sgl-project/sglang/pull/42806)

## #47276: AMD attempt 2 passed 13 functional jobs, four JIT unit jobs and one benchmark. MI355X Stage C failed at checkout of the superseded synthetic merge SHA db2c5714 and ran zero tests. The one-GPU and fabric B jobs remain queued without runners or steps. The current candidate passed the stubbed CPU ABI check for hist_topk_paged. Independent numerical coverage remains open.

Tracking key: `pr47276-amd-monokernel-coverage`.

Next action: Verify the two queued jobs. After integration and commit approval, verify the new AMD attempt checks out its intended merge revision and runs Stage C. On allocated MI355X, qualify decode and target verification with --enable-amd-monokernel and the fused indexer disabled, confirm hist_topk_paged dispatch and compare top-k with the standard path.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183170)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142686329411)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/job/142725183197)
- [Evidence](https://github.com/sgl-project/sglang/pull/47276/files)

## #47276: The Rust multimodal HTTP 400 matches upstream correction a8e50640. Published 4905a7b4 lacks it. Signed local candidate 809c0df4 inherits it on f4bc7351, preserves the seven-file PR patch and passed five CPU proxy-routing controls. It remains unpublished while AMD attempt 2 is active.

Tracking key: `pr47276-rust-vlm-upstream-integration`.

Next action: After AMD finishes, verify the live branch and main, then publish the validated candidate with an exact lease if applicable. Obtain maintainer approval of the new commit and verify executed Base and AMD steps. Record the Rust URL case as skipped if the upstream proxy condition applies.

- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/142718503344)
- [Evidence](https://github.com/sgl-project/sglang/commit/a8e50640672e58438adfac617f84941ff9c00609)
- [Evidence](https://github.com/sgl-project/sglang/actions/runs/46613480044/attempts/2)
