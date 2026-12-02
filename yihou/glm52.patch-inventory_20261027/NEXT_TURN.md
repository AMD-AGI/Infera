# Next-turn PR collection

Defined by the owner on **2026-11-25**: the previous follow-up shortlist excluding #47278 and owner-paused #47872. The collection contains six owned PRs plus external/read-only #45524. #46824 remains a retirement candidate outside this collection.

## December 2 #45484 rebase and CI handoff

With owner authorization, rebased and pushed signed `2b055cbf6f6a` onto main `9faead370bf3`. Range-diff matched all three commits, the three PR file blobs are identical, and scoped pre-commit and three isolated offloader CPU tests passed. The standard package-level CPU entry point needs local `pybase64`. GPU verification for the new revision is pending.

The PR is Ready and retains `run-ci`. The new [Base run](https://github.com/sgl-project/sglang/actions/runs/46860751376) needs maintainer `/approve-ci` for the new commit. [AMD attempt 2](https://github.com/sgl-project/sglang/actions/runs/46811408778/attempts/2) refers to `d1645410a659`, with three MI35x GPU jobs still queued at publication.

The prior [Base attempt 2](https://github.com/sgl-project/sglang/actions/runs/46811404737/attempts/2) passed ten CPU shards and failed the multimodal routed-expert fixture, returning four unexpanded input IDs instead of 40. The same assertion [failed on unmodified main](https://github.com/sgl-project/sglang/actions/runs/46813623758/job/143229919586). Merged [#54597](https://github.com/sgl-project/sglang/pull/54597) uses the real non-speculative algorithm in the fixture, and the exact test [ran and passed](https://github.com/sgl-project/sglang/actions/runs/46818989685/job/143247877924) on the upstream fix source. Full Base remains pending on the new PR head.

[#54588](https://github.com/sgl-project/sglang/pull/54588) affects the runtime package. The [Base change detector](https://github.com/sgl-project/sglang/actions/runs/46815097399/job/143234661893) selected it. The [Base gate](https://github.com/sgl-project/sglang/actions/runs/46815097399/job/143234704389) skipped tests because the PR was Draft and lacked `run-ci`. Metadata checks ran. The [AMD workflow](https://github.com/sgl-project/sglang/actions/runs/46815097262) reported `action_required`. When the PR is ready, a maintainer can use `/tag-and-rerun-ci` to label and approve its current commit.

## December 2 update for #46822 and #45484

| PR | Current state | Base CI / next action |
|---|---|---|
| [#46822](https://github.com/sgl-project/sglang/pull/46822) | Merged by HaiShaw on December 1 at 06:12 UTC, commit `6fa2c6dc94` | Base passed on `8970befee3e2`. HaiShaw and RolaoDenthu approved the code. |
| [#45484](https://github.com/sgl-project/sglang/pull/45484) | Ready at `d1645410a659`, rebased on main `18e91d62d52e` | [New Base run](https://github.com/sgl-project/sglang/actions/runs/46811404737) requires maintainer `/approve-ci` for this commit. The PR has `run-ci`. |

The previous #45484 [Base attempt](https://github.com/sgl-project/sglang/actions/runs/46570886783/attempts/2) failed two CPU tests in Base A. The MUSA FlashAttention public signature differed from the parent backend, and the global-config ratchet flagged a raw `disable_chunked_prefix_cache` read. Merged upstream [#54315](https://github.com/sgl-project/sglang/pull/54315) fixes both. The rebase keeps the three signed offloader commits and the same three PR file blobs. Scoped pre-commit and three isolated offloader CPU tests passed. Source checks verified all three affected MUSA signatures match the parent and the existing CI scanner finds no raw-config reads in that MUSA module.

## December 1 update for #46822 and #45484

| PR | Current head | Base CI | Next action |
|---|---|---|---|
| [#46822](https://github.com/sgl-project/sglang/pull/46822) | `8970befee3e2` | [Base attempt 2](https://github.com/sgl-project/sglang/actions/runs/46352941098/attempts/2) passed with 12 Base A, 17 Base B, and 6 Base C jobs. | Human review and approval. |
| [#45484](https://github.com/sgl-project/sglang/pull/45484) | `33e0b7c9642c` | [New Base run](https://github.com/sgl-project/sglang/actions/runs/46570886783) was created for the signed merge of main `c006cc6a87aa`. | A maintainer comments `/approve-ci` for this commit. The PR already has `run-ci`. |

On #45484's [previous Base attempt](https://github.com/sgl-project/sglang/actions/runs/45572742572/attempts/2), the split draft-extend test hit a stale `act_quant` argument in the KPool indexer on the tested checkout. One Base B job failed during tests and seven others failed their fail-fast checks before tests. [SGLang #53107](https://github.com/sgl-project/sglang/pull/53107) removes the stale argument and is included in the merge. All three offloader PR files are byte-identical to the previous head. Scoped pre-commit and three CPU tests using the isolated production functions passed.

## November 30 update for #46822 and #45484

| PR | Current head | Base CI | Next action |
|---|---|---|---|
| [#46822](https://github.com/sgl-project/sglang/pull/46822) | `8970befee3e2` | [Base attempt 2](https://github.com/sgl-project/sglang/actions/runs/46352941098/attempts/2) passed 11 CPU shards and the Base A single-GPU job. | As of 08:25 UTC, all 17 Base B GPU jobs await runners. No failed jobs in this attempt. |
| [#45484](https://github.com/sgl-project/sglang/pull/45484) | `71e55ddc2c0c` | [Base attempt 2](https://github.com/sgl-project/sglang/actions/runs/45572742572/attempts/2) passed 12 CPU shards and the Base A single-GPU job. | As of 08:25 UTC, all 17 Base B GPU jobs await runners. No failed jobs in this attempt. |

For #46822, merged SGLang main `8ccd7e56df87` into the existing PR branch, preserving the earlier maintainer merges. The conflict was in the idle-indexer test file. The resolution keeps main's reduced suite and the PR's ROCm eager-idle and active/capture checks. GitHub reports the new head mergeable. Scoped pre-commit and both CPU regression methods passed with the production Python extracted to isolate external imports for the CPU run. Full local pytest collection was blocked by missing `pybase64`. The prior Base failure was the missing GigaChat4 streaming-parser fixture, now present in main via [#53225](https://github.com/sgl-project/sglang/pull/53225).

## November 25 rebase and CI admission snapshot

All six owned PRs were replayed onto SGLang main `5f241eb8ba6c` (the commit merging #47278; use the complete SHA in `maintenance/next_turn.json`). Each was pushed with an exact old-head lease, preserving yihou DCO and without coauthor/assistant trailers. All six are mergeable. External #45524 was not modified.

| PR | Purpose | State | Published head | run-ci | Maintainer action |
|---|---|---|---|---|---|
| [#47276](https://github.com/sgl-project/sglang/pull/47276) | Optional fused indexer logits/top-k | Ready | `d334464b7225` | Yes | `/approve-ci` on the new head |
| [#47897](https://github.com/sgl-project/sglang/pull/47897) | Paged MQA logits | Ready | `d6cb51b6500f` | Yes | `/approve-ci` on the new head |
| [#45484](https://github.com/sgl-project/sglang/pull/45484) | OffloaderV2 shuffled-weight tag preservation | Ready | `8e6eca78f9a2` | No | `/tag-and-rerun-ci` |
| [#46822](https://github.com/sgl-project/sglang/pull/46822) | Eager idle HIP indexer early return | Ready | `16f18d9a04e1` | No | `/tag-and-rerun-ci` |
| [#46819](https://github.com/sgl-project/sglang/pull/46819) | DCP gather metadata caching | Draft | `74116b2c056d` | No | `/tag-and-rerun-ci`; Draft gate still applies |
| [#46826](https://github.com/sgl-project/sglang/pull/46826) | ROCm PD+DCP decode enablement | Draft | `dba5922c0a46` | No | `/tag-and-rerun-ci`; Draft gate still applies |
| [#45524](https://github.com/sgl-project/sglang/pull/45524) | PP prefill producer-before-KV-send ordering (external) | Ready | `5818b0bf466c` | Yes | No change requested; preserve existing passing Base |

## Why labels alone are insufficient

Pinned main [5f241eb8ba6c](https://github.com/sgl-project/sglang/commit/5f241eb8ba6cb43b5dde2d0e57f3ab1c482202ef) uses `pull_request_target` with `approval-mode: commit`. For this low-permission author, the run-ci label must be present and the exact PR commit must carry a successful `ci/run-ci-approved` status. All six new owned heads currently lack that status. An authorized maintainer can use `/tag-and-rerun-ci` to label/approve, or `/approve-ci` when the label already exists. Bare UI labeling, ordinary retries and UI reruns do not approve the commit. See [the Base finish instruction](https://github.com/sgl-project/sglang/blob/5f241eb8ba6cb43b5dde2d0e57f3ab1c482202ef/.github/workflows/pr-test.yml#L538).

**#46819 and #46826 remain Draft.** Main skips tests on Draft PRs regardless of labels/approval. This task did not promote them; current performance/transport or graph/numerical/e2e blockers remain. Arrange CI admission when those Ready gates are satisfied, rather than treating labeling as functional-test execution.

## Compatibility and local validation

- #45484: follow main’s `srt/layers/offloader.py` move in the tests; migrate AMD suite registration. Three checked-in CPU tests passed.
- #46822: preserve the focused HIP extension and main’s current idle/result handling. Four checked-in CPU tests passed.
- #46819: retain main’s Mooncake test helpers and CUDA runner; migrate the obsolete AMD JIT suite to `base-a-jit-kernel-unit`. Two checked-in CPU metadata tests passed.
- #46826: preserve main’s NPU PD allowance and standalone ROCm HiCache behavior. The additional ROCm PD decode remains limited to no HiCache. Seven checked-in config tests passed, including both compatibility controls. Earlier #46824 merge-dependency references are superseded by generic collapsed-draft support in main; current runtime/graph qualification remains.
- #47276/#47897: kernel and launch-policy blobs are identical to their previous published heads. Each checked-in CPU host-dispatch test passed; #47897 retains the persistent-schedule Aiter fallback.

**18 CPU tests passed**, using the checked-in tests and actual production ASTs with optional GPU/server imports isolated. This is not full-package collection, GPU numerical validation or new e2e/throughput evidence. All PR-scoped hooks passed; the #46819 suite and #46826 formatting failures were corrected and the failed hooks rechecked. Historical GPU/performance evidence remains revision-specific.

Artifacts: ignored local `runtime/next-turn-20261125/` contains branch manifests, CPU runner/results, scoped-hook logs and final live PR/label/approval snapshots. No files or branches belonging to other people were rewritten.

## Holds and monitoring

#47278 is excluded from next-turn and is now in main. #47872 remains owner-paused. The existing scheduled kernel monitor retains its configured scope; this collection definition is not an implicit expansion of its retry allowlist. Temporary interactive write holds on #47276/#47897 are released after publication; fresh approval-gate requirements are recorded in the worker prompt.
