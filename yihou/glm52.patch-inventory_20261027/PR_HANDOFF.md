# Public PR handoff and daily status

Last successful GitHub refresh: **2026-12-08T06:11:33.901658+00:00**. Author: `dorado269`.

**83 PRs: 20 open (9 ready / 11 draft), 40 merged, 23 closed unmerged.** Includes historical work outside GLM-5.2; external authors are listed separately.

Ready means non-draft, not maintainer approval or passed functional CI. GitHub mergeability is a snapshot, not a merge recommendation.

Daily refresh: 09:00 UTC (17:00 Asia/Shanghai), on the configured maintenance host. A timestamp older than 36 hours requires operator investigation. Raw CI counts can include multiple workflows; skipped/draft/permission gates do not establish executed test coverage.

Task owner is yihou until an explicit delegate is recorded. Requested reviewers are not assumed to have accepted work. Edit curated notes to record a named delegate, evidence and the next action; the updater preserves those notes and flags changed heads.

Priority P0 = historical frozen-image behavior / required reproduction inputs; P1 = related current-main kernel ports and evidence packaging; P2 = other GLM fixes; P3 = unrelated or comparison work. See [deployment requirements](https://github.com/AMD-AGI/Infera/blob/dev/pd_opt/glm_5.2_agentx/yihou/glm52.patch-inventory_20261027/LLR37_DEPLOYMENT_PRIORITY.md).

## Active work

| Priority | PR / purpose | State / head | Historical 47k-class deployment | Ready action | Merge action / waiting on |
|---|---|---|---|---|---|
| P1 | [AMD-AGI/Infera #221](https://github.com/AMD-AGI/Infera/pull/221) — Publish six KernelForge families and their historical evidence. | DRAFT / `b8b3938d6b` | EVIDENCE/TOOLING: useful for handoff; not a serving dependency or an Infera core inference fix. | Retarget/reconcile with main after merged #220. Resolve 20 unavailable external fixtures; validate the 502 redacted derivatives before presenting them as tested kernels, or scope the PR explicitly to archival evidence. Re-run catalog validation/CPU checks after retarget. | Yihou/delegate: scope and evidence decision; maintainers: catalog review and CI on main. Historical results apply to original bytes, not renamed derivatives. |
| P1 | [sgl-project/sglang #47276](https://github.com/sgl-project/sglang/pull/47276) — Speed up gfx950 fused indexer logits/top-k for MTP verify rows. | READY / `4905a7b41f` | OPTIONAL K01 FAMILY PORT: the added fused-indexer path is off in llr37, and later llr42 activation was not retained. | Already Ready. Already Ready. Preserve independent numerical evidence and coordinate #45307; bind final source/run IDs to a public result bundle when available. | Base audit 2026-12-08T06:09:59.729010+00:00: Attempt 5 retained 42 successful jobs by step timestamps, including the approving gate, 11 Stage A and 15 Stage B functional jobs, five JIT unit jobs, and three benchmarks. The only shard with new tests passed six of 27 files before TestRustServerMm.test_single_image_url returned HTTP 400 because pinned media required a direct route. Twenty files did not execute. The missing Rust artifact was restored from cache before tests. The waiter, another shard's health check, and finish failed downstream. Both Stage C jobs skipped. Targeted AMD also applies because the monokernel calls the changed gfx950 logits interface with the fused indexer off. AMD attempt 2 ended with 13 functional passes, four JIT unit passes, one benchmark pass, two cancellations before tests, and a checkout failure. The AMD run and suite still report queued with no newer jobs visible. Launcher recovery check (owner_requested): blocked / missing_current_head_or_base_run. CI maintainers should reconcile AMD run 46613480044 and suite 126069848409. Once terminal, recheck main and the fork, validate and publish the scoped integration with an exact lease, then obtain maintainer approval for the published commit. Verify actual Base Stage B/C and targeted AMD execution, counting conditional Rust URL skips separately. Seek human review, assess the nonblocking wave64 suggestion, and coordinate #45307. On allocated MI355X, test monokernel decode and target verification with the fused indexer off. Archive exact source, image, installed Aiter and sgl-amd-mono revisions, raw runs, and independent numerics. Keep this optional port off in frozen llr37. |
| P1 | [sgl-project/sglang #47872](https://github.com/sgl-project/sglang/pull/47872) — Provide opt-in long-context top-k on compact page tables with exact sampling fallbacks. | READY / `d60269391f` | K01 REQUIRED FAMILY PORT: historical top-k belongs to the active llr37 indexer; this opt-in replacement has a different implementation and is slower in the measured 32k case. | Already Ready. Ready restored after the underflow repair, import-guard regression and exact-source MI355X validation. The temporary correctness Draft is resolved; retain opt-in behavior and the historical performance limits. | Base audit 2026-12-08T06:09:59.729010+00:00: Historical and unrefreshed. Archived Base attempt 1 passed at dccb51e0. The redesign pause is neither a current pass nor a failure. Resume only on owner instruction. Preserve opt-in behavior, exact fallback, ties, the 32k serving regression, and exact-source and long-context validation limits. |
| P1 | [sgl-project/sglang #47897](https://github.com/sgl-project/sglang/pull/47897) — Speed up gfx950 decode logits while preserving paired-row tails and fallback dispatch. | READY / `8c69beb3b8` | K01 REQUIRED FAMILY PORT: historical indexer logits are active in llr37; this corrected main-based implementation is not byte-identical to the frozen overlay. | Already Ready. Already Ready. Preserve existing hardware evidence and the paired-row regression; archived raw run-to-source bundle is still a handoff follow-up. | Base audit 2026-12-08T06:09:59.729010+00:00: Attempt 1 has run-ci but no ci/run-ci-approved for the exact head. Change detection and the gate job succeeded, but the gate took Skip tests. Finish failed at Require that tests ran. Eighteen jobs skipped and no functional, build, or JIT jobs ran. Targeted AMD remains relevant because the shared ROCm wrapper changes Aiter/Gluon dispatch. AMD attempt 1 is action_required and has no jobs. Launcher recovery check (owner_requested): blocked / missing_current_head_or_base_run. An authorized maintainer can use /approve-ci on the unchanged head for diagnostic Base or approve the qualified integration after publication. Preserve grouped and persistent Aiter fallback and upstream's bitwise valid-logit assertion. On allocated MI355X, trace both Gluon launchers with fused write and separate quantization at 96-row verification and rank-local DCP. Compare valid logits, top-k, and warm pooled timing for unequal pairs, late page mismatch, tails, and fallback. Seek human review and archive source, image, compiler pin, and raw runs. Short-context GSM8K is a smoke test, and frozen llr37 throughput measures the whole stack. |
| P2 | [sgl-project/sglang #45484](https://github.com/sgl-project/sglang/pull/45484) — Preserve the Aiter is_shuffled weight tag through offload/onload. | READY / `2b055cbf6f` | NOT IN LLR37: OffloaderV2 weight offload is not HiCache. | Already Ready. No remaining author-side promotion step. Historical MI355X onload coverage and current CPU validation are recorded separately. | The PR retains run-ci. An authorized maintainer uses /approve-ci for 2b055cbf6f6a, then confirm test execution in [Base](https://github.com/sgl-project/sglang/actions/runs/46860751376). AMD attempt 2 on d1645410a659 was still queued at publication and covers only that prior head. |
| P2 | [sgl-project/sglang #46819](https://github.com/sgl-project/sglang/pull/46819) — Cache DCP gather metadata instead of rebuilding it per transfer. | DRAFT / `74116b2c05` | NOT IN LLR37: DCP metadata optimization; the peak uses DPA4/DCP1. | CPU-first option: narrow to the independently measured cache and update tests/body. If retaining pinned-index/priority changes, qualify their lifetime, interference and PP ordering on allocated hardware. Preserve producer wait. | Maintainer /tag-and-rerun-ci; run-ci is absent. Keep Draft until existing runtime/performance/graph qualification is resolved; Draft skips tests. |
| P2 | [sgl-project/sglang #46826](https://github.com/sgl-project/sglang/pull/46826) — Allow DCP decode behind DCP1 prefill when transport/backend support it. | DRAFT / `dba5922c0a` | NOT IN LLR37: constrained ROCm DCP enablement. | Complete the supported-configuration coverage with #46824; preserve rejection of unqualified graph/layout combinations. Backend/default policy is already tested; do not wait again for merged #44322. | Maintainer /tag-and-rerun-ci; run-ci is absent. Keep Draft until existing runtime/performance/graph qualification is resolved; Draft skips tests. |
| P3 | [AMD-AGI/Infera #228](https://github.com/AMD-AGI/Infera/pull/228) — Permanent Draft tracker for 48k deployment priorities, implementation PRs and experiment references. | DRAFT / `e4bbc2a471` | COORDINATION ONLY: the main-based 48k deployment/PR handoff; not runtime code. | PERMANENT DRAFT: for view and track only. Never promote this documentation PR to Ready. | DO NOT MERGE. Maintain the open Draft as the team coordination surface; review/merge priorities apply to linked implementation PRs only. |
| TRIAGE | [AMD-AGI/AKLR #510](https://github.com/AMD-AGI/AKLR/pull/510) — perf(sglang): DeepSeek-V4.1's mHC boundary and the norm after it as one op at decode rows | DRAFT / `ddc56a8eee` | Unclassified: inspect before adding to a deployment | New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [AMD-AGI/AKLR #511](https://github.com/AMD-AGI/AKLR/pull/511) — feat(sglang): DeepSeek-V4.1-Flash's MXFP8 linears at decode rows on gfx950's aiter route | DRAFT / `600448ee5d` | Unclassified: inspect before adding to a deployment | New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [AMD-AGI/AKLR #512](https://github.com/AMD-AGI/AKLR/pull/512) — perf(sglang): dsv4_sparse_decode@1.0, DeepSeek-V4.1-Flash's sparse decode attention at the DP-attention decode rows | DRAFT / `061ebd0e34` | Unclassified: inspect before adding to a deployment | New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [AMD-AGI/AKLR #513](https://github.com/AMD-AGI/AKLR/pull/513) — feat(sglang): DeepSeek-V4.1-Flash's MoE experts at EP4 through fused_moe@1.0 on SGLang 0.5.23 | DRAFT / `95d358ca20` | Unclassified: inspect before adding to a deployment | New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [AMD-AGI/AKLR #514](https://github.com/AMD-AGI/AKLR/pull/514) — feat(plugins/sglang): DeepSeek-V4.1's low-ratio indexer on all three branches at DSpark verify rows (SGLang 0.5.23) | DRAFT / `9626d36fa1` | Unclassified: inspect before adding to a deployment | New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [AMD-AGI/Infera #259](https://github.com/AMD-AGI/Infera/pull/259) — feat(agent_sys): one Claude Code installer for skills and o11y; experiment-result-packup skill; README tutorial | READY / `819a2f29b3` | Unclassified: inspect before adding to a deployment | Already Ready. New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [SemiAnalysisAI/InferenceX #5331](https://github.com/SemiAnalysisAI/InferenceX/pull/5331) — [AMD][AgentX] DeepSeek-V4.1-Flash SGLang 2P1D on MI355X / [AMD][AgentX] 新增 MI355X 上的 DeepSeek-V4.1-Flash SGLang 2P1D 配方 | DRAFT / `0bb04b2720` | Unclassified: inspect before adding to a deployment | New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [SemiAnalysisAI/InferenceX #5345](https://github.com/SemiAnalysisAI/InferenceX/pull/5345) — [AMD][AgentX] Add DeepSeek-V4.1-Flash MI355X release PD sweep / [AMD][AgentX] 新增 DeepSeek-V4.1-Flash MI355X release PD 测试点 | READY / `8a5f7d3669` | Unclassified: inspect before adding to a deployment | Already Ready. New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [sgl-project/sglang #54588](https://github.com/sgl-project/sglang/pull/54588) — [Fix] [AMD] engram: Allocate rank-local host shards in HIP GTT | READY / `bbb1e729f9` | Unclassified: inspect before adding to a deployment | Already Ready. New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [sgl-project/sglang #54589](https://github.com/sgl-project/sglang/pull/54589) — [Doc] [AMD] cookbook: Add DeepSeek-V4.1 Flash single-node PD on MI355X | DRAFT / `87269c9def` | Unclassified: inspect before adding to a deployment | New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [sgl-project/sglang #54695](https://github.com/sgl-project/sglang/pull/54695) — [Doc] [AMD] cookbook: Add DeepSeek-V4.1-Flash release PD on MI355X | READY / `7abc2b35a8` | Unclassified: inspect before adding to a deployment | Already Ready. New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |
| TRIAGE | [uppinote20/claude-dashboard #118](https://github.com/uppinote20/claude-dashboard/pull/118) — feat: add calibrate-pricing command for contracted gateway rates | READY / `4b4e51933f` | Unclassified: inspect before adding to a deployment | Already Ready. New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes. | Resolve current review and required CI; no automatic merge certification. |

## Handoff details

### [AMD-AGI/Infera #221](https://github.com/AMD-AGI/Infera/pull/221) — Publish six KernelForge families and their historical evidence.

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `dev/yihou/kernel-registry` @ `c80d852fce60ecee5706fd7cd86d847e6d4643b3` / `dev/yihou/glm52-kernel-catalog` @ `b8b3938d6b7c8713711a7f0859e3f5c7bf548935`.
- **Review / CI:** no decision; mergeability MERGEABLE / CLEAN; 0 unresolved inline threads. Checks: SUCCESS 3. Reviews: none.
- **Last curated action:** 2026-11-02: reconciled current GitHub state and archived evidence for handoff.
- **Latest GitHub activity:** PR updated 2026-10-28T10:55:40Z; no issue comments.
- **Evidence freshness:** Recorded head unchanged; evidence retains its stated limits. Notes last assessed 2026-11-02; new comments/reviews still require human triage.
- **Activity triage:** GitHub activity timestamp matches the curated audit.
- **Evidence / pack-up:** PR reports 741 payload hashes, 113 generated records, 103 measurements, six CPU semantic references, Ruff/Pyright; 239 payloads unchanged and 502 changed by redaction. See agent_sys/kernel_registry/catalogs/glm52/{README,REDACTION,EVIDENCE}.md in the PR.
- **To Ready:** Retarget/reconcile with main after merged #220. Resolve 20 unavailable external fixtures; validate the 502 redacted derivatives before presenting them as tested kernels, or scope the PR explicitly to archival evidence. Re-run catalog validation/CPU checks after retarget.
- **To merge / dependency:** Yihou/delegate: scope and evidence decision; maintainers: catalog review and CI on main. Historical results apply to original bytes, not renamed derivatives.

Validation entry points (run in an isolated checkout at the recorded head; allocate a pool node for GPU commands):

```sh
# Follow the catalog README validation commands at the exact PR head.
```

### [sgl-project/sglang #47276](https://github.com/sgl-project/sglang/pull/47276) — Speed up gfx950 fused indexer logits/top-k for MTP verify rows.

- **State / responsibility:** READY; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: 1am9trash, hubertlu-tw, kkHuang-amd, HaiShaw, Fridge003, YAMY1234, rainj-me, DarkSharpness, BBuf, celve, HydraQYH, yuan-luo.
- **Base / head:** `main` @ `5d521f0d2a2be2b89e813776b07d1a826e1f5014` / `yihou/kf-fused-indexer-gfx950` @ `4905a7b41f27f8340a87a2650ef2a0ed6c5488e9`.
- **Review / CI:** REVIEW_REQUIRED; mergeability MERGEABLE / BLOCKED; 1 unresolved inline threads. Checks: FAILURE 4, SKIPPED 45, SUCCESS 57. Reviews: claude: COMMENTED (2026-10-29T13:35:23Z), sglang-bot: APPROVED (2026-11-30T08:51:28Z).
- **Last curated action:** Automated 3-hour audit 2026-12-08T06:09:59.729010+00:00: Reverified the owned Ready head, exact-commit approval, minimum-base ancestry, and the December 5 reservation, comment, handler success, and attempt 5 test execution. Confirmed the failing traceback uses the old PR fixture, not the fixed fixture in the separate sparse prefetch checkout. Both signed local patches match by range-diff. All seven touched upstream files are unchanged between the candidate parent and current main. Nine CPU proxy controls and both fixture decorators passed. No helper request or push. The unchanged head would repeat the known failure and the AMD workflow cancels older runs on new pushes. Launcher recovery check (owner_requested): blocked / missing_current_head_or_base_run.
- **Latest GitHub activity:** [Latest comment 2026-12-05T15:09:17Z](https://github.com/sgl-project/sglang/pull/47276#issuecomment-7440172598); PR updated 2026-12-05T15:59:25Z.
- **Evidence freshness:** HEAD CHANGED: re-audit evidence from d334464b72. Notes last assessed 2026-12-08; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** PR-reported bit-identical logits/top-2048/K-write controls and real-acceptance TP8 GSM8K; isolated whole-call 1.20–1.36x; serving ITL used simulated acceptance 3.61. Historical [glm52.llrepro-kf-ar-topk.packup_20261024](https://github.com/AMD-AGI/Infera/blob/dev/pd_opt/glm_5.2_agentx/yihou/glm52.llrepro-kf-ar-topk.packup_20261024/README.md) is a related source family, not a verified final-port run mapping.
- **To Ready:** Already Ready. Preserve independent numerical evidence and coordinate #45307; bind final source/run IDs to a public result bundle when available.
- **To merge / dependency:** Base audit 2026-12-08T06:09:59.729010+00:00: Attempt 5 retained 42 successful jobs by step timestamps, including the approving gate, 11 Stage A and 15 Stage B functional jobs, five JIT unit jobs, and three benchmarks. The only shard with new tests passed six of 27 files before TestRustServerMm.test_single_image_url returned HTTP 400 because pinned media required a direct route. Twenty files did not execute. The missing Rust artifact was restored from cache before tests. The waiter, another shard's health check, and finish failed downstream. Both Stage C jobs skipped. Targeted AMD also applies because the monokernel calls the changed gfx950 logits interface with the fused indexer off. AMD attempt 2 ended with 13 functional passes, four JIT unit passes, one benchmark pass, two cancellations before tests, and a checkout failure. The AMD run and suite still report queued with no newer jobs visible. Launcher recovery check (owner_requested): blocked / missing_current_head_or_base_run. CI maintainers should reconcile AMD run 46613480044 and suite 126069848409. Once terminal, recheck main and the fork, validate and publish the scoped integration with an exact lease, then obtain maintainer approval for the published commit. Verify actual Base Stage B/C and targeted AMD execution, counting conditional Rust URL skips separately. Seek human review, assess the nonblocking wave64 suggestion, and coordinate #45307. On allocated MI355X, test monokernel decode and target verification with the fused indexer off. Archive exact source, image, installed Aiter and sgl-amd-mono revisions, raw runs, and independent numerics. Keep this optional port off in frozen llr37.

- Unresolved [review thread](https://github.com/sgl-project/sglang/pull/47276#discussion_r4736779838) in `python/sglang/kernels/jit/csrc/dsa_gfx950/paged_mqa_logits.cuh` (outdated=False); inspect the current diff before resolving.
- Red-check entry points: [wait-for-base-b](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719116511); [base-b-test-1-gpu-small / base-b-test-1-gpu-small (7)](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719118191); [base-b-test-1-gpu-large / base-b-test-1-gpu-large (1)](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145719117447); [pr-test-finish](https://github.com/sgl-project/sglang/actions/runs/46613476071/job/145733759034).

Validation entry points (run in an isolated checkout at the recorded head; allocate a pool node for GPU commands):

```sh
# GPU: use a pool node; exact architecture/flags are in the PR
PYTHONPATH=python python -m pytest -q test/registered/amd/test_dsa_gfx950_fused_indexer.py
```

### [sgl-project/sglang #47872](https://github.com/sgl-project/sglang/pull/47872) — Provide opt-in long-context top-k on compact page tables with exact sampling fallbacks.

- **State / responsibility:** READY; yihou; active tracking paused by owner pending leader-requested redesign. GitHub assignees: none. Requested reviewers: 1am9trash, hubertlu-tw, kkHuang-amd, HaiShaw, Fridge003, YAMY1234, rainj-me, DarkSharpness, BBuf, celve, HydraQYH, yuan-luo.
- **Base / head:** `main` @ `e1cd0c55e553b3f9440f23835e9ac2777f2bfe92` / `yihou/kf-triton-topk-gfx950` @ `d60269391fbb071a74e190ff7acabf0819aa5546`.
- **Review / CI:** REVIEW_REQUIRED; mergeability MERGEABLE / BLOCKED; 2 unresolved inline threads. Checks: FAILURE 15, SKIPPED 80, SUCCESS 83. Reviews: claude: COMMENTED (2026-11-02T07:47:39Z), sglang-bot: COMMENTED (2026-11-29T03:43:25Z).
- **Last curated action:** Automated 3-hour audit 2026-12-08T06:09:59.729010+00:00: Owner-paused and configured read-only. No query or mutation.
- **Latest GitHub activity:** [Latest comment 2026-11-19T01:46:32Z](https://github.com/sgl-project/sglang/pull/47872#issuecomment-6997141745); PR updated 2026-11-29T03:43:26Z.
- **Evidence freshness:** HEAD CHANGED: re-audit evidence from 1061c29838. Notes last assessed 2026-12-08; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** [Historical indexer source](https://github.com/AMD-AGI/Infera/blob/b563462fa4a20b4a6f563d279de14ddee455b343/yihou/glm52.patch-inventory_20261027/patches/K01-kf-decode-kernel-overlay.NEWFILES.diff); [PR evidence](https://github.com/sgl-project/sglang/pull/47872). Author reports exact overflow fallback, valid nondeterministic boundary ties and 1.5–1.9x isolated speedup at 400k contexts/72+ rows, but about 1.3% slower serving at 32k with simulated acceptance 3.61. Real-acceptance GSM8K .953 from one server is a smoke test. Maintenance reproduced candidate underflow in the actual GPU pipeline: original 256 valid slots instead of 2048; fixed 2048 unique valid slots and all 5 GPU tests pass without skips. Run kf47872-20261102T1038Z-topk-underflow used MI355X and the public v0.5.22 ROCm10 image, Torch 2.11.0+rocm10.0.0 / Triton 3.8.0. [Pinned source, CPU/GPU records and reproduction scripts](https://github.com/AMD-AGI/Infera/tree/dev/pd_opt/glm_5.2_agentx/yihou/glm52.patch-inventory_20261027/validation/kf_47872). The GPU runner uses the exact module/tests with namespace and CI-registration shims for the older image; no new server/model/performance result is claimed.
- **To Ready:** Ready restored after the underflow repair, import-guard regression and exact-source MI355X validation. The temporary correctness Draft is resolved; retain opt-in behavior and the historical performance limits.
- **To merge / dependency:** Base audit 2026-12-08T06:09:59.729010+00:00: Historical and unrefreshed. Archived Base attempt 1 passed at dccb51e0. The redesign pause is neither a current pass nor a failure. Resume only on owner instruction. Preserve opt-in behavior, exact fallback, ties, the 32k serving regression, and exact-source and long-context validation limits.

- Unresolved [review thread](https://github.com/sgl-project/sglang/pull/47872#discussion_r4729908666) in `python/sglang/kernels/ops/attention/dsa/triton_topk_transform.py` (outdated=False); inspect the current diff before resolving.
- Unresolved [review thread](https://github.com/sgl-project/sglang/pull/47872#discussion_r4729908667) in `python/sglang/kernels/ops/attention/dsa/triton_topk_transform.py` (outdated=False); inspect the current diff before resolving.
- Red-check entry points: [base-b-disaggregation-test-large-8-gpu-amd-mi35x (rocm10, linux-mi35x-gpu-8.fabric)](https://github.com/sgl-project/sglang/actions/runs/44479273883/job/135413156752); [pr-test-amd-finish](https://github.com/sgl-project/sglang/actions/runs/44479273883/job/135876488181); [wait-for-base-b](https://github.com/sgl-project/sglang/actions/runs/44479274015/job/135426496637); [call-jit-kernel-tests / jit-kernel-unit-test-1-gpu-large](https://github.com/sgl-project/sglang/actions/runs/44479274015/job/135407737053); [call-jit-kernel-tests / jit-kernel-benchmark-test-1-gpu-large](https://github.com/sgl-project/sglang/actions/runs/44479274015/job/135407737136); remaining checks are in the linked PR and JSON snapshot.

Validation entry points (run in an isolated checkout at the recorded head; allocate a pool node for GPU commands):

```sh
PYTHONPATH=python python -m pytest -q test/registered/amd/test_dsa_triton_topk_transform.py
PYTHONPATH=python python -m pytest -q test/registered/unit/layers/attention/test_dsa_triton_topk_gate.py
```

### [sgl-project/sglang #47897](https://github.com/sgl-project/sglang/pull/47897) — Speed up gfx950 decode logits while preserving paired-row tails and fallback dispatch.

- **State / responsibility:** READY; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: DarkSharpness, HaiShaw, BBuf, celve, HydraQYH, yuan-luo.
- **Base / head:** `main` @ `82d51db75150c3d5061784b117e16b2ddd5f7ffb` / `yihou/kf-gluon-indexer-logits-gfx950` @ `8c69beb3b8557a01c4b204d3d5495bc11ade5d4d`.
- **Review / CI:** REVIEW_REQUIRED; mergeability CONFLICTING / DIRTY; 1 unresolved inline threads. Checks: FAILURE 1, SKIPPED 37, SUCCESS 11. Reviews: claude: COMMENTED (2026-11-02T09:31:07Z), sglang-bot: COMMENTED (2026-11-29T03:47:59Z).
- **Last curated action:** Automated 3-hour audit 2026-12-08T06:09:59.729010+00:00: Reverified the owned Ready head, minimum-base ancestry, missing approval, and conflicted mergeability. A read-only three-way preview against main fba287ba reproduced one grouped next_n wrapper conflict. CPU controls passed for upstream #48426 and source inspection confirmed that its deterministic row budget is used by the ragged path, not the paged decode caller under review. No helper request, speculative resolution, or device test. Launcher recovery check (owner_requested): blocked / missing_current_head_or_base_run.
- **Latest GitHub activity:** [Latest comment 2026-11-24T06:21:16Z](https://github.com/sgl-project/sglang/pull/47897#issuecomment-7123846157); PR updated 2026-11-30T15:09:01Z.
- **Evidence freshness:** HEAD CHANGED: re-audit evidence from d6cb51b650. Notes last assessed 2026-12-08; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** [Historical indexer source](https://github.com/AMD-AGI/Infera/blob/b563462fa4a20b4a6f563d279de14ddee455b343/yihou/glm52.patch-inventory_20261027/patches/K01-kf-decode-kernel-overlay.NEWFILES.diff); [PR evidence](https://github.com/sgl-project/sglang/pull/47897). The c2cacf5f candidate matches the frozen indexer module; the PR fixes its fused-pair tail omission. Author reports 2.67–3.06x isolated long-context logits, numerical/top-k checks, and real-acceptance GSM8K means .934 main/.927 PR with overlapping ranges. GSM8K is a short-context smoke test. Serving timings used simulated acceptance 3.61 in a single-node setup, not the frozen PD/AgentX setup. Local PR_NOTES.md and working_process.md identify validation scripts; raw results are not yet a public archived bundle.
- **To Ready:** Already Ready. Preserve existing hardware evidence and the paired-row regression; archived raw run-to-source bundle is still a handoff follow-up.
- **To merge / dependency:** Base audit 2026-12-08T06:09:59.729010+00:00: Attempt 1 has run-ci but no ci/run-ci-approved for the exact head. Change detection and the gate job succeeded, but the gate took Skip tests. Finish failed at Require that tests ran. Eighteen jobs skipped and no functional, build, or JIT jobs ran. Targeted AMD remains relevant because the shared ROCm wrapper changes Aiter/Gluon dispatch. AMD attempt 1 is action_required and has no jobs. Launcher recovery check (owner_requested): blocked / missing_current_head_or_base_run. An authorized maintainer can use /approve-ci on the unchanged head for diagnostic Base or approve the qualified integration after publication. Preserve grouped and persistent Aiter fallback and upstream's bitwise valid-logit assertion. On allocated MI355X, trace both Gluon launchers with fused write and separate quantization at 96-row verification and rank-local DCP. Compare valid logits, top-k, and warm pooled timing for unequal pairs, late page mismatch, tails, and fallback. Seek human review and archive source, image, compiler pin, and raw runs. Short-context GSM8K is a smoke test, and frozen llr37 throughput measures the whole stack.

- Unresolved [review thread](https://github.com/sgl-project/sglang/pull/47897#discussion_r4729919473) in `python/sglang/kernels/ops/attention/dsa/paged_mqa_logits.py` (outdated=False); inspect the current diff before resolving.
- Red-check entry points: [pr-test-finish](https://github.com/sgl-project/sglang/actions/runs/46446821819/job/141946604433).

Validation entry points (run in an isolated checkout at the recorded head; allocate a pool node for GPU commands):

```sh
PYTHONPATH=python python -m pytest -q test/registered/amd/test_dsa_gluon_paged_mqa_logits.py
PYTHONPATH=python python -m pytest -q test/registered/unit/layers/attention/test_dsa_mqa_logits_chunking.py
```

### [sgl-project/sglang #45484](https://github.com/sgl-project/sglang/pull/45484) — Preserve the Aiter is_shuffled weight tag through offload/onload.

- **State / responsibility:** READY; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: merrymercy, Ying1123, Fridge003, ispobock, HaiShaw, ch-wan, BBuf, Edwardf0t1.
- **Base / head:** `main` @ `9faead370bf336a170a6b6c1e87d61b2c795aa5d` / `fix/offloader-keep-is-shuffled` @ `2b055cbf6f6afeb873b70f485e18663df0df97d8`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: FAILURE 1, SKIPPED 37, SUCCESS 11. Reviews: none.
- **Last curated action:** Rebased and pushed signed 2b055cbf6f6a onto main 9faead370bf3 on December 2 with owner authorization. All three offloader file blobs and commit patches are unchanged. Scoped pre-commit and three isolated CPU tests passed. Main includes #54597, whose targeted CI passed the exact multimodal fixture that failed on the prior head and unmodified main. Full Base on the new head is pending.
- **Latest GitHub activity:** [Latest comment 2026-12-02T04:56:31Z](https://github.com/sgl-project/sglang/pull/45484#issuecomment-7335416198); PR updated 2026-12-02T10:24:34Z.
- **Evidence freshness:** Recorded head unchanged; evidence retains its stated limits. Notes last assessed 2026-12-02; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** [glm52.v0521-offloaderv2.packup_20261015](https://github.com/AMD-AGI/Infera/blob/dev/pd_opt/glm_5.2_agentx/yihou/glm52.v0521-offloaderv2.packup_20261015/README.md) ofs0c/ofg3c/ofg2c 23/23 each; AST-equivalent port, CPU 3+2 and allocated MI355X two-onload-cycle test. Full-model rerun is not an automatic Ready gate.
- **To Ready:** No remaining author-side promotion step. Historical MI355X onload coverage and current CPU validation are recorded separately.
- **To merge / dependency:** The PR retains run-ci. An authorized maintainer uses /approve-ci for 2b055cbf6f6a, then confirm test execution in [Base](https://github.com/sgl-project/sglang/actions/runs/46860751376). AMD attempt 2 on d1645410a659 was still queued at publication and covers only that prior head.

- Red-check entry points: [pr-test-finish](https://github.com/sgl-project/sglang/actions/runs/46860751376/job/143389275118).

Validation entry points (run in an isolated checkout at the recorded head; allocate a pool node for GPU commands):

```sh
PYTHONPATH=python python -m pytest -q test/registered/unit/utils/test_offloader.py
# Existing GPU command; allocate a pool node if rerunning
PYTHONPATH=python python test/registered/model_loading/test_offloader_shuffled_weights.py
```

### [sgl-project/sglang #46819](https://github.com/sgl-project/sglang/pull/46819) — Cache DCP gather metadata instead of rebuilding it per transfer.

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `main` @ `5f241eb8ba6cb43b5dde2d0e57f3ab1c482202ef` / `yihou/glm52-dcp-pack-cache-20261027` @ `74116b2c056d539e8d1fb92b1ed4e1bdf74becb0`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: FAILURE 1, SKIPPED 34, SUCCESS 10. Reviews: none.
- **Last curated action:** 2026-11-25 next-turn: rebased onto 5f241eb8ba6c, signed 74116b2c056d pushed with exact lease; scoped hooks and 2 checked-in CPU tests pass with optional imports isolated. No new GPU/e2e claim.
- **Latest GitHub activity:** [Latest comment 2026-10-27T11:02:43Z](https://github.com/sgl-project/sglang/pull/46819#issuecomment-6440276807); PR updated 2026-11-25T05:37:10Z.
- **Evidence freshness:** Recorded head unchanged; evidence retains its stated limits. Notes last assessed 2026-11-25; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** [glm52.dcpx-pack-fix-best.packup_20261023](https://github.com/AMD-AGI/Infera/blob/dev/pd_opt/glm_5.2_agentx/yihou/glm52.dcpx-pack-fix-best.packup_20261023/README.md) dcpx8c/9/10; current-head MI355X 3 tests +16 subtests, CPU 8+4; isolated cache medians 39.57→17.15 /39.09→17.07 /130.42→107.52 us. dcpx10 also removed a wait; its combined speedup does not transfer to this PR.
- **To Ready:** CPU-first option: narrow to the independently measured cache and update tests/body. If retaining pinned-index/priority changes, qualify their lifetime, interference and PP ordering on allocated hardware. Preserve producer wait.
- **To merge / dependency:** Maintainer /tag-and-rerun-ci; run-ci is absent. Keep Draft until existing runtime/performance/graph qualification is resolved; Draft skips tests.

- Red-check entry points: [pr-test-finish](https://github.com/sgl-project/sglang/actions/runs/45554785515/job/139004196957).

Validation entry points (run in an isolated checkout at the recorded head; allocate a pool node for GPU commands):

```sh
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=python python -m pytest -q test/registered/unit/disaggregation/test_dcp_pack_metadata.py test/registered/unit/disaggregation/test_dcp_pack.py
# GPU only when qualifying the retained stream/lifetime changes
PYTHONPATH=python python -m pytest -q test/registered/kernels/ops/kvcache/test_pd_dcp_gather.py
```

### [sgl-project/sglang #46826](https://github.com/sgl-project/sglang/pull/46826) — Allow DCP decode behind DCP1 prefill when transport/backend support it.

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `main` @ `5f241eb8ba6cb43b5dde2d0e57f3ab1c482202ef` / `yihou/rocm-dcp-pd-config-20261027` @ `dba5922c0a46508df00507a04c38bd80306e5404`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: FAILURE 1, SKIPPED 34, SUCCESS 10. Reviews: none.
- **Last curated action:** 2026-11-25 next-turn: rebased onto 5f241eb8ba6c, signed dba5922c0a46 pushed with exact lease; scoped hooks and 7 checked-in CPU tests pass with optional imports isolated. No new GPU/e2e claim.
- **Latest GitHub activity:** [Latest comment 2026-11-02T04:22:46Z](https://github.com/sgl-project/sglang/pull/46826#issuecomment-6568996226); PR updated 2026-11-25T05:39:41Z.
- **Evidence freshness:** Recorded head unchanged; evidence retains its stated limits. Notes last assessed 2026-11-25; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** [glm52.dcp4-pd.packup_20261022](https://github.com/AMD-AGI/Infera/blob/dev/pd_opt/glm_5.2_agentx/yihou/glm52.dcp4-pd.packup_20261022/README.md) pdBe-r1; current 12 CPU tests +13 subtests cover implicit Triton and a2a Q-rep defaults. Combined graph/coverage gap remains.
- **To Ready:** Complete the supported-configuration coverage with #46824; preserve rejection of unqualified graph/layout combinations. Backend/default policy is already tested; do not wait again for merged #44322.
- **To merge / dependency:** Maintainer /tag-and-rerun-ci; run-ci is absent. Keep Draft until existing runtime/performance/graph qualification is resolved; Draft skips tests.

- Red-check entry points: [pr-test-finish](https://github.com/sgl-project/sglang/actions/runs/45554983648/job/139004862719).

Validation entry points (run in an isolated checkout at the recorded head; allocate a pool node for GPU commands):

```sh
PYTHONPATH=python python -m pytest -q test/registered/unit/test_dsa_pd_dcp_config.py test/registered/unit/test_dsa_dcp_backend_defaults.py
```

### [AMD-AGI/Infera #228](https://github.com/AMD-AGI/Infera/pull/228) — Permanent Draft tracker for 48k deployment priorities, implementation PRs and experiment references.

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: xiaobochen-amd, jiejingzhangamd, limou102.
- **Base / head:** `main` @ `8847491c2856d5bc43e230f413c62afe68147e46` / `dev/yihou/glm52-pr-tracking` @ `e4bbc2a471ee6b8c657654e3c3e5a5e1ccaeea62`.
- **Review / CI:** REVIEW_REQUIRED; mergeability MERGEABLE / BLOCKED; 0 unresolved inline threads. Checks: SKIPPED 8, SUCCESS 4. Reviews: none.
- **Last curated action:** 2026-11-02: owner requested permanent Draft for view/track; converted #228 to Draft and added a daily Draft-state guard.
- **Latest GitHub activity:** PR updated 2026-12-08T03:10:38Z; no issue comments.
- **Evidence freshness:** HEAD CHANGED: re-audit evidence from 2cb681fc1e. Notes last assessed 2026-11-02; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** Five Markdown files from main 8847491c; applicable pre-commit hooks and diff check passed; 21 pinned archive references and local links checked; restricted repository identifiers excluded. Separate publisher safety tests: 14 CPU tests.
- **To Ready:** PERMANENT DRAFT: for view and track only. Never promote this documentation PR to Ready.
- **To merge / dependency:** DO NOT MERGE. Maintain the open Draft as the team coordination surface; review/merge priorities apply to linked implementation PRs only.

Validation entry points (run in an isolated checkout at the recorded head; allocate a pool node for GPU commands):

```sh
pre-commit run --files docs/glm52-pr-tracking/*.md
git diff --check
```

### [AMD-AGI/AKLR #510](https://github.com/AMD-AGI/AKLR/pull/510) — perf(sglang): DeepSeek-V4.1's mHC boundary and the norm after it as one op at decode rows

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `main` @ `61fb0fce43f81f892e4e28ade66fdd7e826a76a9` / `dsv41-decode-mhc` @ `ddc56a8eee2ced6f357e487f224eb0320b9f5fe6`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: SKIPPED 23, SUCCESS 7. Reviews: none.
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** PR updated 2026-12-07T03:43:42Z; no issue comments.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

### [AMD-AGI/AKLR #511](https://github.com/AMD-AGI/AKLR/pull/511) — feat(sglang): DeepSeek-V4.1-Flash's MXFP8 linears at decode rows on gfx950's aiter route

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `main` @ `61fb0fce43f81f892e4e28ade66fdd7e826a76a9` / `dsv41-decode-gemm` @ `600448ee5dc79c5fb99b5b1c206a2d9787ee1651`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: SKIPPED 23, SUCCESS 7. Reviews: none.
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** PR updated 2026-12-07T03:43:31Z; no issue comments.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

### [AMD-AGI/AKLR #512](https://github.com/AMD-AGI/AKLR/pull/512) — perf(sglang): dsv4_sparse_decode@1.0, DeepSeek-V4.1-Flash's sparse decode attention at the DP-attention decode rows

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `main` @ `61fb0fce43f81f892e4e28ade66fdd7e826a76a9` / `dsv41-decode-smla` @ `061ebd0e34326124045fe79969960276990fc445`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: SKIPPED 13, SUCCESS 2. Reviews: none.
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** PR updated 2026-12-07T03:42:53Z; no issue comments.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

### [AMD-AGI/AKLR #513](https://github.com/AMD-AGI/AKLR/pull/513) — feat(sglang): DeepSeek-V4.1-Flash's MoE experts at EP4 through fused_moe@1.0 on SGLang 0.5.23

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `main` @ `61fb0fce43f81f892e4e28ade66fdd7e826a76a9` / `dsv41-decode-moe` @ `95d358ca200083a1a731a4c6e2d71ce527bb10db`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: SKIPPED 23, SUCCESS 7. Reviews: none.
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** PR updated 2026-12-07T03:43:13Z; no issue comments.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

### [AMD-AGI/AKLR #514](https://github.com/AMD-AGI/AKLR/pull/514) — feat(plugins/sglang): DeepSeek-V4.1's low-ratio indexer on all three branches at DSpark verify rows (SGLang 0.5.23)

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `main` @ `61fb0fce43f81f892e4e28ade66fdd7e826a76a9` / `dsv41-decode-indexer` @ `9626d36fa15f721f9f0b2718d5a4e79b9d235c2b`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: SKIPPED 23, SUCCESS 7. Reviews: none.
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** PR updated 2026-12-07T03:43:24Z; no issue comments.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

### [AMD-AGI/Infera #259](https://github.com/AMD-AGI/Infera/pull/259) — feat(agent_sys): one Claude Code installer for skills and o11y; experiment-result-packup skill; README tutorial

- **State / responsibility:** READY; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: xiaobochen-amd, jiejingzhangamd, limou102.
- **Base / head:** `main` @ `d144ac1f4830410ab879566bbd13e402364fcb80` / `dev/yihou/agent_sys/experiment_packup_skill` @ `819a2f29b3a92a113d853faf5b6c8d036b17acf8`.
- **Review / CI:** REVIEW_REQUIRED; mergeability MERGEABLE / BLOCKED; 0 unresolved inline threads. Checks: CANCELLED 7, SUCCESS 9. Reviews: none.
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** PR updated 2026-12-03T09:28:25Z; no issue comments.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

### [SemiAnalysisAI/InferenceX #5331](https://github.com/SemiAnalysisAI/InferenceX/pull/5331) — [AMD][AgentX] DeepSeek-V4.1-Flash SGLang 2P1D on MI355X / [AMD][AgentX] 新增 MI355X 上的 DeepSeek-V4.1-Flash SGLang 2P1D 配方

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `main` @ `129ca31a89430fc3c23199699b737a7b3df957d0` / `yihou/mi355x-dsv41flash-sglang-2p1d` @ `0bb04b2720ecc573e68af99f02dd94480ed20d8e`.
- **Review / CI:** no decision; mergeability CONFLICTING / DIRTY; 0 unresolved inline threads. Checks: SKIPPED 3, SUCCESS 3. Reviews: none.
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** [Latest comment 2026-12-02T05:11:58Z](https://github.com/SemiAnalysisAI/InferenceX/pull/5331#issuecomment-7335683472); PR updated 2026-12-02T05:12:45Z.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

### [SemiAnalysisAI/InferenceX #5345](https://github.com/SemiAnalysisAI/InferenceX/pull/5345) — [AMD][AgentX] Add DeepSeek-V4.1-Flash MI355X release PD sweep / [AMD][AgentX] 新增 DeepSeek-V4.1-Flash MI355X release PD 测试点

- **State / responsibility:** READY; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: billishyahao, chunfangamd, seungrokj, 1am9trash, zijiecode.
- **Base / head:** `main` @ `8f78c2b88e044fb16b52116aeb833295b76a0841` / `yihou/mi355x-dsv41flash-sglang-release-pd-c768` @ `8a5f7d3669bc5473ef2b5624375bf1b8ac4e59c4`.
- **Review / CI:** no decision; mergeability CONFLICTING / DIRTY; 0 unresolved inline threads. Checks: CANCELLED 1, FAILURE 3, SKIPPED 17, SUCCESS 14. Reviews: claude: COMMENTED (2026-12-02T11:46:30Z).
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** [Latest comment 2026-12-02T12:10:54Z](https://github.com/SemiAnalysisAI/InferenceX/pull/5345#issuecomment-7344956484); PR updated 2026-12-04T06:59:48Z.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

- Red-check entry points: [Tests](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47032866200/job/144001739471); [multi-node agentic / (lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111, false, deepseek-ai/Deep... / dsv41flash fp4 cluster:mi355x-amds sgl 2P (TP2/EP2/DPA) x 1D (TP4/EP4/DPA) mtp dram KV offload hicache c768](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47032866562/job/144705685196); [multi-node agentic eval / (lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111, false, deepseek-ai... / dsv41flash fp4 cluster:mi355x-amds sgl 2P (TP2/EP2/DPA) x 1D (TP4/EP4/DPA) mtp dram KV offload hicache c1024 \| eval-only](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47032866562/job/144705685271).

### [sgl-project/sglang #54588](https://github.com/sgl-project/sglang/pull/54588) — [Fix] [AMD] engram: Allocate rank-local host shards in HIP GTT

- **State / responsibility:** READY; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: merrymercy, Ying1123, hnyls2002, xiezhq-hermann, hanming-lu, yizhang2077, hzh0425, ispobock, alphabetc1, huangtingwei9988, Fridge003, HaiShaw, ch-wan, BBuf, Edwardf0t1, wisclmy0611, zijiexia, JustinTong0323, sogalin.
- **Base / head:** `main` @ `fcf43983d947ed7fbc1fd6d518c7a5c5c12b5f1d` / `yihou/rocm-engram-gtt` @ `bbb1e729f9f879db37bb424b615075af5035d50c`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: FAILURE 2, NEUTRAL 1, SKIPPED 67, SUCCESS 19. Reviews: claude: COMMENTED (2026-12-02T10:38:21Z).
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** [Latest comment 2026-12-02T05:10:06Z](https://github.com/sgl-project/sglang/pull/54588#issuecomment-7335651195); PR updated 2026-12-02T10:39:04Z.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

- Red-check entry points: [pr-test-finish](https://github.com/sgl-project/sglang/actions/runs/46815097399/job/143234755356); [pr-test-finish](https://github.com/sgl-project/sglang/actions/runs/46863196737/job/143397759224).

### [sgl-project/sglang #54589](https://github.com/sgl-project/sglang/pull/54589) — [Doc] [AMD] cookbook: Add DeepSeek-V4.1 Flash single-node PD on MI355X

- **State / responsibility:** DRAFT; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `main` @ `fcf43983d947ed7fbc1fd6d518c7a5c5c12b5f1d` / `yihou/dsv41-mi355x-pd-cookbook` @ `87269c9defdff469d31b8c7a1493efe96ee8e8c4`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: NEUTRAL 1, SKIPPED 38, SUCCESS 11. Reviews: none.
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** [Latest comment 2026-12-02T05:11:06Z](https://github.com/sgl-project/sglang/pull/54589#issuecomment-7335668558); PR updated 2026-12-02T05:11:25Z.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

### [sgl-project/sglang #54695](https://github.com/sgl-project/sglang/pull/54695) — [Doc] [AMD] cookbook: Add DeepSeek-V4.1-Flash release PD on MI355X

- **State / responsibility:** READY; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: wisclmy0611, zijiexia, JustinTong0323, sogalin.
- **Base / head:** `main` @ `0c0bbf2e6d2c9bc9845e781b28692d456f33f773` / `yihou/dsv41-mi355x-release-pd-c768-cookbook` @ `7abc2b35a85bb649deb34fbc6586e5951beaba07`.
- **Review / CI:** REVIEW_REQUIRED; mergeability UNKNOWN / UNKNOWN; 0 unresolved inline threads. Checks: NEUTRAL 1, SKIPPED 38, SUCCESS 11. Reviews: claude: COMMENTED (2026-12-02T11:42:23Z).
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** [Latest comment 2026-12-02T11:42:24Z](https://github.com/sgl-project/sglang/pull/54695#issuecomment-7344292861); PR updated 2026-12-03T04:07:29Z.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

### [uppinote20/claude-dashboard #118](https://github.com/uppinote20/claude-dashboard/pull/118) — feat: add calibrate-pricing command for contracted gateway rates

- **State / responsibility:** READY; yihou; delegate unassigned. GitHub assignees: none. Requested reviewers: none requested.
- **Base / head:** `main` @ `24458736e52f900a34f2fd000bc11c629ed77e7b` / `feat/calibrate-pricing` @ `4b4e51933fa178f674e4ecbcf8f85eb06beeabc2`.
- **Review / CI:** CHANGES_REQUESTED; mergeability MERGEABLE / BLOCKED; 0 unresolved inline threads. Checks: FAILURE 1, SKIPPED 2. Reviews: uppinote20: CHANGES_REQUESTED (2026-11-16T11:40:47Z).
- **Last curated action:** Discovered by the daily author-wide query.
- **Latest GitHub activity:** [Latest comment 2026-11-12T11:52:54Z](https://github.com/uppinote20/claude-dashboard/pull/118#issuecomment-6822855403); PR updated 2026-11-26T04:35:32Z.
- **Evidence freshness:** NOT AUDITED. Notes last assessed unrecorded; new comments/reviews still require human triage.
- **Activity triage:** NEW/UNAUDITED ACTIVITY: inspect new comments, reviews, checks and dependency changes.
- **Evidence / pack-up:** No curated evidence yet; inspect the PR.
- **To Ready:** New/unclassified PR: review diff, purpose, ownership, evidence and dependencies; write curated handoff notes.
- **To merge / dependency:** Resolve current review and required CI; no automatic merge certification.

- Red-check entry points: [Vercel](https://vercel.com/git/authorize?team=uppinote&slug=uppinote&teamId=team_D2tUDJGTLb40ESjOzznqmYrg&type=github&job=%7B%22headInfo%22%3A%7B%22sha%22%3A%224b4e51933fa178f674e4ecbcf8f85eb06beeabc2%22%7D%2C%22id%22%3A%22Qmcw8mdUdb5uqbzRR6SdrzgndG1WFAiMYwF5wf3LKFbmqJ%22%2C%22org%22%3A%22uppinote20%22%2C%22prId%22%3A118%2C%22repo%22%3A%22claude-dashboard%22%7D).

## External dependencies and equivalent work

These PRs belong to their original authors. Contribute evidence there; do not open duplicates or edit their branches.

| PR | Purpose | State / head | Dependency / next action |
|---|---|---|---|
| [AMD-AGI/Infera #210](https://github.com/AMD-AGI/Infera/pull/210) | v0.5.22 integrated image recipe | MERGED / `8859b247ce` | Merged image history; reproduce pinned fdbafb60 source rather than substitute arbitrary main. |
| [SemiAnalysisAI/InferenceX #4629](https://github.com/SemiAnalysisAI/InferenceX/pull/4629) | Publish the Infera SGLang AgentX PD recipe. | CLOSED / `89594d7f51` | Upstream #33059/#46830/#46820; progress externally owned absorb-BMM #46918 for issue #46829, now covered by scoped MI355X validation (CI/review/merge and image integration remain); select an image with these plus merged #21194 and remove engine patches. Coordinate #630/#47117, diagnose platform RDMA bring-up, complete sweep and review. |
| [sgl-project/sglang #21194](https://github.com/sgl-project/sglang/pull/21194) | Fix GLM PP construction on stages without an embedding. | MERGED / `2059478e21` | Validate a pinned image carrying the merged fix. No duplicate filing; preserve historical source and attribution. |
| [sgl-project/sglang #34465](https://github.com/sgl-project/sglang/pull/34465) | Earlier PP non-first-rank hidden-size proposal | CLOSED / `62cd16df78` | Closed unmerged. Third-party #21194 subsequently merged on October 29 and guards the GLM-5.2 PP construction failure. Validate image inclusion; no new duplicate S13 filing. Preserve archived source and attribution. |
| [sgl-project/sglang #35233](https://github.com/sgl-project/sglang/pull/35233) | HiCache host-pointer alias resolution | MERGED / `c29e6054f5` | Merged into base lineage; do not reapply old #33968 workaround. |
| [sgl-project/sglang #41395](https://github.com/sgl-project/sglang/pull/41395) | Early-send consumer completion | MERGED / `9fc5f30621` | Merged in frozen base; preserve separate producer patch. |
| [sgl-project/sglang #42553](https://github.com/sgl-project/sglang/pull/42553) | Host-allocation pointer handling | MERGED / `b2de502825` | Merged upstream; retain correct frozen-source behavior. |
| [sgl-project/sglang #45524](https://github.com/sgl-project/sglang/pull/45524) | Producer event before non-final PP KV send | CLOSED / `8c6880fd78` | Base audit 2026-12-08T06:09:59.729010+00:00: The closed external head has run-ci but no exact-commit approval. Change detection succeeded and the gate took Skip tests. Finish failed its test-execution check. Eighteen jobs skipped and no functional, build, or JIT jobs ran. No additional workflow logs were investigated. No PR retry or branch work. Preserve eaglewangao-us attribution and the PP1 NIXL FlyDSL evidence. Before retiring the frozen producer patch, the deployment owner should qualify dynamic-chunk Mooncake and NIXL, linker verdicts and skipped-send ordering, GSM8K, and relevant ROCm and AWQ paths. Include packed draft layouts under state-slot pressure where applicable. Qualify #50958 and HBM lending separately if enabled. |
| [sgl-project/sglang #46918](https://github.com/sgl-project/sglang/pull/46918) | Keep absorb-BMM hand tuning while limiting the waves-per-EU budget that may trigger the gfx950 compiler abort. | CLOSED / `bb5ae4af94` | Base audit 2026-12-08T06:09:59.729010+00:00: Historical and unrefreshed. Base at bb5ae4af passed the gate and 36 functional jobs. Two Stage B shards cancelled before tests. Finish attributed the aggregate result to cancellation. JIT skipped. Original author yu-depend and upstream maintainers own the original coverage and integration history. Preserve attribution, the frozen workaround, and scoped MI355X evidence at 9763ef56 alongside #49732. |
| [AMD-AGI/Infera #222](https://github.com/AMD-AGI/Infera/pull/222) | Advertise the KV-events port allocated by srt-slurm. | MERGED / `f668fbf773` | Use a release carrying this fix; verify allocated endpoints with colocated prefills. |
| [NVIDIA/srt-slurm #630](https://github.com/NVIDIA/srt-slurm/pull/630) | Launch Infera frontends with etcd-registered SGLang workers. | MERGED / `290bc0de4b` | Complete frontend integration review; reconcile the recipe backport when merged. |
| [kvcache-ai/Mooncake #4540](https://github.com/kvcache-ai/Mooncake/pull/4540) | Select destination-local GPU write rails. | MERGED / `2ae1f3dfed` | Coordinate fabric-specific validation and review; not a first-version universal prerequisite. |
| [kvcache-ai/Mooncake #4541](https://github.com/kvcache-ai/Mooncake/pull/4541) | Make RDMA ACK timeout configurable. | MERGED / `0b29369693` | Coordinate fabric-specific validation and review; do not attribute RDMA registration EINVAL to ACK timeout without evidence. |
| [sgl-project/sglang #45307](https://github.com/sgl-project/sglang/pull/45307) | Overlapping gfx950 fused indexer optimization | READY / `1255a0a4ed` | Coordinate overlap with our #47276; rebase whichever lands second. |
| [sgl-project/sglang #47117](https://github.com/sgl-project/sglang/pull/47117) | Document Infera GLM-5.2 PD on MI355X. | CLOSED / `3e89cdc460` | Original author llying-001 owns code and promotion; coordinate cookbook review/merge with InferenceX #4629. Maintainer approval is needed for Mintlify fork preview. Lint passes; Base is green only through documentation filtering with functional suites skipped. Extra is blocked by Draft, not a test assertion. Yihou supports evidence/command review without taking over the branch. |
| [ROCm/aiter #6697](https://github.com/ROCm/aiter/pull/6697) | Related upstream MoE sort-into-GEMM1 experiment; not our five-hook KF port. | READY / `9a20161613` | External author: resolve current main conflicts and respond to the design objection about merging sorting into GEMM1. Track relevance; do not duplicate or modify the author branch. Our separate five-patch MoE port remains held until an active path and current-baseline gain are demonstrated. |
| [SemiAnalysisAI/InferenceX-app #1542](https://github.com/SemiAnalysisAI/InferenceX-app/pull/1542) | Display the Infera SGLang framework name in the dashboard. | MERGED / `f79b6e9545` | Dashboard review/merge after recipe coordination. |
| [kvcache-ai/Mooncake #4340](https://github.com/kvcache-ai/Mooncake/pull/4340) | HIP IPC suballocation relocation | READY / `6e8885249f` | salexspb owns root fix; our R018/R019 evidence is posted. Not used in llr37 RDMA recipe. |
| [kvcache-ai/Mooncake #4953](https://github.com/kvcache-ai/Mooncake/pull/4953) | Asynchronous HIP copy submission | MERGED / `41112e77f4` | Track interaction with #5005; source API unchanged, combined runtime not qualified. |
| [kvcache-ai/Mooncake #5030](https://github.com/kvcache-ai/Mooncake/pull/5030) | Wheel structured-ranges packaging fix | MERGED / `a068e70bef` | Merged and included in #5005 rebase; prior wheel blocker cleared. |
| [kvcache-ai/Mooncake #5144](https://github.com/kvcache-ai/Mooncake/pull/5144) | CUDA guard target generated-header include path | MERGED / `39c861c81e` | Existing fix for current #5005 inherited CUDA build failure; follow merge then rebase, no duplicate. |
| [sgl-project/sglang #39768](https://github.com/sgl-project/sglang/pull/39768) | PP prefill/DCP transfer work | READY / `b892b1f0e3` | Overlap coordination for #46819; do not infer required dependency. |
| [sgl-project/sglang #42163](https://github.com/sgl-project/sglang/pull/42163) | Shard transfer queues across rooms | READY / `0a84599392` | YAMY1234 owns the draft. Our dcpx/g4tune data is posted; mixed-shard TPOT regression disclosed. Not used in llr37. |
| [sgl-project/sglang #43299](https://github.com/sgl-project/sglang/pull/43299) | Non-CUDA/NIXL producer synchronization | MERGED / `b5d0769169` | Merged; distinct from open #45524. |
| [sgl-project/sglang #43782](https://github.com/sgl-project/sglang/pull/43782) | DCP gather kernel changes | READY / `dfdfc5502a` | Overlap coordination for #46819; compare final source if it lands. |
| [sgl-project/sglang #44322](https://github.com/sgl-project/sglang/pull/44322) | ROCm DCP backend and sharding policy | MERGED / `b8a0a1ac70` | Merged; old D10/D11 backend dependency cleared. Do not keep waiting for this PR. |
| [sgl-project/sglang #44724](https://github.com/sgl-project/sglang/pull/44724) | DCP transfer staging changes | READY / `2ae31e9a73` | Overlap coordination for #46819; not an established merge prerequisite. |
| [sgl-project/sglang #45156](https://github.com/sgl-project/sglang/pull/45156) | Initialize the active idle attention backend | READY / `c02b88d488` | WQW-Git owns the fix; our duplicate #45483 is closed. Maintainer CI/review; no exact-head hardware claim. |
| [sgl-project/sglang #45337](https://github.com/sgl-project/sglang/pull/45337) | Validate prefill_complete using effective attention DP | MERGED / `46d27d5f66` | nvjullin owns the fix; address performance-review concerns. Historical on_complete item; llr37 uses completion, not prefill_complete. |
| [sgl-project/sglang #45453](https://github.com/sgl-project/sglang/pull/45453) | Agree across ranks before deferred KV release | MERGED / `2647c3761e` | Merged release hunk; residual empty-queue polling guard has no current reproducer. |
| [sgl-project/sglang #45796](https://github.com/sgl-project/sglang/pull/45796) | Copy host lengths before graph padding | MERGED / `e122674f23` | Merged; covers R24/R25 later row-count fault. |
| [sgl-project/sglang #46424](https://github.com/sgl-project/sglang/pull/46424) | Sparse output batch-major padding | MERGED / `e536a1144f` | Merged; no duplicate D23. Not the baked page-table row patch. |
| [sgl-project/sglang #46861](https://github.com/sgl-project/sglang/pull/46861) | Shared fused-KV allocation workaround on ROCm | MERGED / `b24937a833` | Merged workaround for #33059 CI baseline issue; not Mooncake root-fix completion. |
| [sgl-project/sglang #47180](https://github.com/sgl-project/sglang/pull/47180) | Q replication with per-tensor FP8 scales | MERGED / `bb767aa490` | Merged; original D22 enablement retired. Separate graph/numerical qualification remains. |
| [sgl-project/sglang #47184](https://github.com/sgl-project/sglang/pull/47184) | Rebase the original PP placeholder-attribute repair. | CLOSED / `ce3087c8bb` | Original author: verify a nightly carrying #21194 and retire this redundant PR. |
| [sgl-project/sglang #45233](https://github.com/sgl-project/sglang/pull/45233) | Speculative penalty accounting proposal | DRAFT / `fe1e6f91db` | Closed unmerged; recheck replacements before reopening work. |

## Issue-only work and patches without a PR

| Issue | State | Updated |
|---|---|---|
| [[Bug] ROCm absorb-BMM hand config aborts Triton compilation at M=256 on gfx950](https://github.com/sgl-project/sglang/issues/46829) | OPEN | 2026-10-27T11:15:22Z |
| [[Bug] ROCm DCP-PD allocator reserve growth precedes HIP resource aborts under burst load](https://github.com/sgl-project/sglang/issues/46831) | OPEN | 2026-10-30T13:42:15Z |

Required unpublished S13, A01, the full historical K01 overlay, I07 and inherited image patches are recorded in [deployment requirements](https://github.com/AMD-AGI/Infera/blob/dev/pd_opt/glm_5.2_agentx/yihou/glm52.patch-inventory_20261027/LLR37_DEPLOYMENT_PRIORITY.md). Remaining exclusions and reasons are in [PR_PACKUP_MAP.md](https://github.com/AMD-AGI/Infera/blob/dev/pd_opt/glm_5.2_agentx/yihou/glm52.patch-inventory_20261027/PR_PACKUP_MAP.md).

## Complete authored history

| PR | Purpose / title | State | Last GitHub update | Next action |
|---|---|---|---|---|
| [AMD-AGI/AKLR #510](https://github.com/AMD-AGI/AKLR/pull/510) | perf(sglang): DeepSeek-V4.1's mHC boundary and the norm after it as one op at decode rows | DRAFT | 2026-12-07T03:43:42Z | See active handoff above |
| [AMD-AGI/AKLR #511](https://github.com/AMD-AGI/AKLR/pull/511) | feat(sglang): DeepSeek-V4.1-Flash's MXFP8 linears at decode rows on gfx950's aiter route | DRAFT | 2026-12-07T03:43:31Z | See active handoff above |
| [AMD-AGI/AKLR #512](https://github.com/AMD-AGI/AKLR/pull/512) | perf(sglang): dsv4_sparse_decode@1.0, DeepSeek-V4.1-Flash's sparse decode attention at the DP-attention decode rows | DRAFT | 2026-12-07T03:42:53Z | See active handoff above |
| [AMD-AGI/AKLR #513](https://github.com/AMD-AGI/AKLR/pull/513) | feat(sglang): DeepSeek-V4.1-Flash's MoE experts at EP4 through fused_moe@1.0 on SGLang 0.5.23 | DRAFT | 2026-12-07T03:43:13Z | See active handoff above |
| [AMD-AGI/AKLR #514](https://github.com/AMD-AGI/AKLR/pull/514) | feat(plugins/sglang): DeepSeek-V4.1's low-ratio indexer on all three branches at DSpark verify rows (SGLang 0.5.23) | DRAFT | 2026-12-07T03:43:24Z | See active handoff above |
| [AMD-AGI/Infera #4](https://github.com/AMD-AGI/Infera/pull/4) |  feat(image): support DeepSeek V4 on MI325X (gfx942) for atom + sglang | MERGED | 2026-07-22T10:18:58Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #7](https://github.com/AMD-AGI/Infera/pull/7) | Upgrade vLLM base image to stable v0.25.1 (digest-pinned) | MERGED | 2026-07-21T11:52:51Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #15](https://github.com/AMD-AGI/Infera/pull/15) | Upgrade SGLang base image to v0.5.15.post1 (official release repo) | MERGED | 2026-07-22T09:53:34Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #18](https://github.com/AMD-AGI/Infera/pull/18) | (WIP)Fix MoRIIO MLA page-length PD corruption on v0.25.1 + GLM-5.1 regression test | CLOSED | 2026-07-23T08:09:00Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #19](https://github.com/AMD-AGI/Infera/pull/19) | feat(sglang): unified Mooncake image — one engine.so, every PD path runtime-decided | MERGED | 2026-07-28T01:54:32Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #25](https://github.com/AMD-AGI/Infera/pull/25) | Feature/Fix: support GLM for all engines mix and vllm moriio pd & adding all to test | MERGED | 2026-07-28T01:53:25Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #29](https://github.com/AMD-AGI/Infera/pull/29) | Yihou.dev.sglang.mooncake.experiment | CLOSED | 2026-07-28T04:35:31Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #31](https://github.com/AMD-AGI/Infera/pull/31) | fix: persist e2e worker logs to shared NFS — and fix the first crash they exposed | MERGED | 2026-07-30T10:41:29Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #33](https://github.com/AMD-AGI/Infera/pull/33) | feat(preflight): mooncake KV-registration mode selector | MERGED | 2026-08-02T04:44:09Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #34](https://github.com/AMD-AGI/Infera/pull/34) | sglang DSA: enable PD + DP-attention + EAGLE MTP on GLM-5.2 / gfx950 (4 patches) | CLOSED | 2026-07-31T11:00:34Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #58](https://github.com/AMD-AGI/Infera/pull/58) | sglang DSA: enable PD + DP-attention + EAGLE MTP on GLM-5.2 / gfx950 (3 patches, rebased onto main) | MERGED | 2026-08-01T10:34:56Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #59](https://github.com/AMD-AGI/Infera/pull/59) | [wip]fix(kvaware+kvd): two bugs blocking KV-aware routing + kvd together on SGLang, with image, docs and repro | CLOSED | 2026-08-03T10:28:28Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #79](https://github.com/AMD-AGI/Infera/pull/79) | fix(glm5.2): the remaining fixes for agentic serving — DSA indexer, ROCm hicache, PD/kvd wiring | MERGED | 2026-08-04T02:55:57Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #84](https://github.com/AMD-AGI/Infera/pull/84) | docs(examples): add a GLM-5.2 1P1D SGLang deployment example | MERGED | 2026-08-04T10:35:48Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #87](https://github.com/AMD-AGI/Infera/pull/87) | docs(sglang): record the MTP penalty-accounting defect we filed but do not patch | CLOSED | 2026-08-21T08:40:25Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #94](https://github.com/AMD-AGI/Infera/pull/94) | chore(examples): drop the GLM-5.2 results/ directory | MERGED | 2026-08-07T07:47:10Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #95](https://github.com/AMD-AGI/Infera/pull/95) | docs(patches): give every patch a schema-checked upstream status record | CLOSED | 2026-08-21T08:40:32Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #123](https://github.com/AMD-AGI/Infera/pull/123) | feat(agent_sys): add env_mgr layered environment manager | MERGED | 2026-08-20T03:26:57Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #124](https://github.com/AMD-AGI/Infera/pull/124) | feat(agent_sys): task_graph — task-management substrate for the agent loop | MERGED | 2026-08-25T09:08:00Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #132](https://github.com/AMD-AGI/Infera/pull/132) | feat(agent_sys): the agent work system — specs, designs, and a running implementation | CLOSED | 2026-10-12T03:36:15Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #142](https://github.com/AMD-AGI/Infera/pull/142) | [draft][agent_sys] task package init | CLOSED | 2026-09-14T09:19:34Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #147](https://github.com/AMD-AGI/Infera/pull/147) | [draft]Dev.yihou.aiopt.kernel opt module | MERGED | 2026-09-02T08:07:58Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #150](https://github.com/AMD-AGI/Infera/pull/150) | Dev.yihou.aiopt.kernel opt module | CLOSED | 2026-09-03T04:49:11Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #151](https://github.com/AMD-AGI/Infera/pull/151) | GLM-5.3 series: engine image, example kits, and parked e2e cases | CLOSED | 2026-09-10T06:52:17Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #154](https://github.com/AMD-AGI/Infera/pull/154) | feat(agent_sys): AgentsView as the o11y panel, one project per run | MERGED | 2026-09-04T15:01:09Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #155](https://github.com/AMD-AGI/Infera/pull/155) | [Draft] agent_sys with agent config | CLOSED | 2026-09-07T05:42:01Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #156](https://github.com/AMD-AGI/Infera/pull/156) | feat(agent_sys): label every runtime directory with the name it alrea… | MERGED | 2026-09-04T09:41:44Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #157](https://github.com/AMD-AGI/Infera/pull/157) | [draft]Dev.yihou.aiopt.task package.concat | CLOSED | 2026-09-08T08:59:57Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #163](https://github.com/AMD-AGI/Infera/pull/163) | GLM-5.3 (glm_moe_dsa): mixed, 1P1D, and a Kubernetes recipe — plus overlay support for SGLang bases | MERGED | 2026-09-11T09:15:20Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #164](https://github.com/AMD-AGI/Infera/pull/164) | Keep an alternative fast-benchmark script for comparison. | CLOSED | 2026-11-02T12:18:15Z | Closed unmerged; comparison-only benchmark tooling. |
| [AMD-AGI/Infera #167](https://github.com/AMD-AGI/Infera/pull/167) | feat(agent_sys): an agent work system, and the five-stage LLM e2e optimisation flow | MERGED | 2026-10-19T08:50:38Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #208](https://github.com/AMD-AGI/Infera/pull/208) | Create, pack, run and share agent_sys tasks from Claude Code. | MERGED | 2026-11-02T07:29:14Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #218](https://github.com/AMD-AGI/Infera/pull/218) | Avoid SIGPIPE false negatives in Mooncake artifact checks. | MERGED | 2026-10-30T06:56:00Z | Merged October 30; optional rebuild backport, no runtime throughput claim. |
| [AMD-AGI/Infera #220](https://github.com/AMD-AGI/Infera/pull/220) | agent_sys: add simple kernel artifact catalogs and skill | MERGED | 2026-10-29T02:18:53Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #221](https://github.com/AMD-AGI/Infera/pull/221) | Publish six KernelForge families and their historical evidence. | DRAFT | 2026-10-28T10:55:40Z | See active handoff above |
| [AMD-AGI/Infera #223](https://github.com/AMD-AGI/Infera/pull/223) | ci(release): build the Rust router once and bundle it in a Linux x86_64 wheel | MERGED | 2026-10-29T07:41:06Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #228](https://github.com/AMD-AGI/Infera/pull/228) | Permanent Draft tracker for 48k deployment priorities, implementation PRs and experiment references. | DRAFT | 2026-12-08T03:10:38Z | See active handoff above |
| [AMD-AGI/Infera #237](https://github.com/AMD-AGI/Infera/pull/237) | Migrate agent_sys Forge workflows to Hyperloom and public AKLR knowledge | MERGED | 2026-11-12T06:28:11Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #238](https://github.com/AMD-AGI/Infera/pull/238) | feat(agent-sys): offer claude-dashboard and link kernel_registry skills in the skill installer | MERGED | 2026-11-26T04:35:32Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #252](https://github.com/AMD-AGI/Infera/pull/252) | feat(agent_sys/o11y): observability and nudging for agent_sys Claude Code fleets | MERGED | 2026-12-02T08:56:51Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Infera #254](https://github.com/AMD-AGI/Infera/pull/254) | docs(agent-sys): plan for a unified Claude Code install of skills and o11y plugins | CLOSED | 2026-12-02T10:24:32Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [AMD-AGI/Infera #259](https://github.com/AMD-AGI/Infera/pull/259) | feat(agent_sys): one Claude Code installer for skills and o11y; experiment-result-packup skill; README tutorial | READY | 2026-12-03T09:28:25Z | See active handoff above |
| [AMD-AGI/Primus-Turbo #387](https://github.com/AMD-AGI/Primus-Turbo/pull/387) | Dev/yihou/bench | MERGED | 2026-08-24T04:04:02Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Primus-Turbo #391](https://github.com/AMD-AGI/Primus-Turbo/pull/391) | bench: FlashInfer B200 sweep aligned with aiter reference | MERGED | 2026-06-23T09:34:51Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Primus-Turbo #394](https://github.com/AMD-AGI/Primus-Turbo/pull/394) | bench: FlashInfer B200 sweep aligned with aiter reference | MERGED | 2026-06-24T04:11:17Z | Merged: retain provenance; no active merge work |
| [AMD-AGI/Primus-Turbo #400](https://github.com/AMD-AGI/Primus-Turbo/pull/400) | Dev.microbench.b200.gptoss | MERGED | 2026-08-24T04:03:56Z | Merged: retain provenance; no active merge work |
| [SemiAnalysisAI/InferenceX #5155](https://github.com/SemiAnalysisAI/InferenceX/pull/5155) | musespark mi355x: append TP4/EP4 concurrency 58 / musespark mi355x：追加 TP4/EP4 并发 58 | CLOSED | 2026-11-24T04:04:47Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [SemiAnalysisAI/InferenceX #5193](https://github.com/SemiAnalysisAI/InferenceX/pull/5193) | musespark mi355x: append TP4/EP4 concurrency 58 / musespark mi355x：追加 TP4/EP4 并发 58 | MERGED | 2026-11-26T06:58:05Z | Merged: retain provenance; no active merge work |
| [SemiAnalysisAI/InferenceX #5331](https://github.com/SemiAnalysisAI/InferenceX/pull/5331) | [AMD][AgentX] DeepSeek-V4.1-Flash SGLang 2P1D on MI355X / [AMD][AgentX] 新增 MI355X 上的 DeepSeek-V4.1-Flash SGLang 2P1D 配方 | DRAFT | 2026-12-02T05:12:45Z | See active handoff above |
| [SemiAnalysisAI/InferenceX #5345](https://github.com/SemiAnalysisAI/InferenceX/pull/5345) | [AMD][AgentX] Add DeepSeek-V4.1-Flash MI355X release PD sweep / [AMD][AgentX] 新增 DeepSeek-V4.1-Flash MI355X release PD 测试点 | READY | 2026-12-04T06:59:48Z | See active handoff above |
| [kvcache-ai/Mooncake #5005](https://github.com/kvcache-ai/Mooncake/pull/5005) | Offer opt-in HIP copy-stream priority without changing the default. | MERGED | 2026-11-12T22:25:03Z | Merged: retain provenance; no active merge work |
| [sgl-project/sglang #33059](https://github.com/sgl-project/sglang/pull/33059) | Make real query rows and padded Aiter metadata agree. | MERGED | 2026-11-09T20:42:39Z | Merged: retain provenance; no active merge work |
| [sgl-project/sglang #33643](https://github.com/sgl-project/sglang/pull/33643) | Speculative penalty token accounting | CLOSED | 2026-10-27T11:08:13Z | Closed; external #45233 also closed unmerged. Search main/replacements before resuming. |
| [sgl-project/sglang #33968](https://github.com/sgl-project/sglang/pull/33968) | Historical HiCache pointer aliases | CLOSED | 2026-10-27T08:06:24Z | Closed as superseded by merged #35233/#42553. |
| [sgl-project/sglang #33970](https://github.com/sgl-project/sglang/pull/33970) | Historical early KV-send completion | CLOSED | 2026-10-27T08:06:44Z | Closed as superseded by merged #41395; separate producer work #45524 remains. |
| [sgl-project/sglang #33973](https://github.com/sgl-project/sglang/pull/33973) | Historical DSA eager host-sync removal | CLOSED | 2026-10-27T11:15:53Z | Closed old draft; follow replacement #46830. |
| [sgl-project/sglang #45483](https://github.com/sgl-project/sglang/pull/45483) | Historical eager-idle backend initialization | CLOSED | 2026-10-27T07:09:42Z | Closed duplicate; follow external #45156. |
| [sgl-project/sglang #45484](https://github.com/sgl-project/sglang/pull/45484) | Preserve the Aiter is_shuffled weight tag through offload/onload. | READY | 2026-12-02T10:24:34Z | See active handoff above |
| [sgl-project/sglang #46819](https://github.com/sgl-project/sglang/pull/46819) | Cache DCP gather metadata instead of rebuilding it per transfer. | DRAFT | 2026-11-25T05:37:10Z | See active handoff above |
| [sgl-project/sglang #46820](https://github.com/sgl-project/sglang/pull/46820) | Keep a blocked metrics consumer from stopping the scheduler. | MERGED | 2026-11-11T10:24:26Z | Merged: retain provenance; no active merge work |
| [sgl-project/sglang #46822](https://github.com/sgl-project/sglang/pull/46822) | Skip HIP DSA indexing when an eager DP rank has no tokens. | MERGED | 2026-12-01T06:12:09Z | Merged: retain provenance; no active merge work |
| [sgl-project/sglang #46824](https://github.com/sgl-project/sglang/pull/46824) | Relayout DCP-sharded draft KV together with target KV. | CLOSED | 2026-12-01T01:27:24Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [sgl-project/sglang #46826](https://github.com/sgl-project/sglang/pull/46826) | Allow DCP decode behind DCP1 prefill when transport/backend support it. | DRAFT | 2026-11-25T05:39:41Z | See active handoff above |
| [sgl-project/sglang #46828](https://github.com/sgl-project/sglang/pull/46828) | D22: optional BF16 kv_b retention | CLOSED | 2026-11-02T04:17:56Z | Closed after merged #47180 supplied FP8 Q-rep enablement; no isolated current-main benefit established. |
| [sgl-project/sglang #46830](https://github.com/sgl-project/sglang/pull/46830) | Remove rank-divergent host syncs that can deadlock DSA eager execution. | MERGED | 2026-11-11T10:22:28Z | Merged: retain provenance; no active merge work |
| [sgl-project/sglang #47276](https://github.com/sgl-project/sglang/pull/47276) | Speed up gfx950 fused indexer logits/top-k for MTP verify rows. | READY | 2026-12-05T15:59:25Z | See active handoff above |
| [sgl-project/sglang #47278](https://github.com/sgl-project/sglang/pull/47278) | Speed up gfx950 FP8 sparse MLA decode with a 64-head split-K plan. | MERGED | 2026-11-25T05:25:08Z | Merged: retain provenance; no active merge work |
| [sgl-project/sglang #47872](https://github.com/sgl-project/sglang/pull/47872) | Provide opt-in long-context top-k on compact page tables with exact sampling fallbacks. | READY | 2026-11-29T03:43:26Z | See active handoff above |
| [sgl-project/sglang #47897](https://github.com/sgl-project/sglang/pull/47897) | Speed up gfx950 decode logits while preserving paired-row tails and fallback dispatch. | READY | 2026-11-30T15:09:01Z | See active handoff above |
| [sgl-project/sglang #49732](https://github.com/sgl-project/sglang/pull/49732) | Continue #46918 under an owned branch: cap ROCm absorb-BMM compile-time wave budget. | MERGED | 2026-11-17T10:03:39Z | Merged: retain provenance; no active merge work |
| [sgl-project/sglang #51739](https://github.com/sgl-project/sglang/pull/51739) | [Doc] [AMD] cookbook: Muse Spark Open MI355X concurrency 58 settings | CLOSED | 2026-11-20T07:22:28Z | Closed unmerged: retained for history; do not infer a fix landed or reopen without rechecking replacements |
| [sgl-project/sglang #51760](https://github.com/sgl-project/sglang/pull/51760) | [Doc] [AMD] cookbook: Muse Spark Open MI355X HiCache frees out-of-window SWA slots | MERGED | 2026-11-25T22:45:26Z | Merged: retain provenance; no active merge work |
| [sgl-project/sglang #54588](https://github.com/sgl-project/sglang/pull/54588) | [Fix] [AMD] engram: Allocate rank-local host shards in HIP GTT | READY | 2026-12-02T10:39:04Z | See active handoff above |
| [sgl-project/sglang #54589](https://github.com/sgl-project/sglang/pull/54589) | [Doc] [AMD] cookbook: Add DeepSeek-V4.1 Flash single-node PD on MI355X | DRAFT | 2026-12-02T05:11:25Z | See active handoff above |
| [sgl-project/sglang #54695](https://github.com/sgl-project/sglang/pull/54695) | [Doc] [AMD] cookbook: Add DeepSeek-V4.1-Flash release PD on MI355X | READY | 2026-12-03T04:07:29Z | See active handoff above |
| [uppinote20/claude-dashboard #118](https://github.com/uppinote20/claude-dashboard/pull/118) | feat: add calibrate-pricing command for contracted gateway rates | READY | 2026-11-26T04:35:32Z | See active handoff above |
| [vllm-project/vllm #69540](https://github.com/vllm-project/vllm/pull/69540) | [KV Offload] Remove O(n) heap compaction stalls in CPU LRU policy | MERGED | 2026-11-30T12:24:39Z | Merged: retain provenance; no active merge work |
| [vllm-project/vllm #69541](https://github.com/vllm-project/vllm/pull/69541) | [ROCm][Perf] Skip chunked-context metadata in ROCM_AITER_FA builders whose layers are all sliding-window | MERGED | 2026-12-02T10:52:39Z | Merged: retain provenance; no active merge work |

The historical llr37-c104 result is 48,713 total tokens/s/GPU (input + output, eight GPUs), using simulated MTP acceptance. PP overlap and decode custom all-reduce have known real-acceptance correctness failures. This table makes no individual-patch speedup or production-correctness claim.
