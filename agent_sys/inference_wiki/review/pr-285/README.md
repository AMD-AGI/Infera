# PR 285 temporary review material

This subdirectory is the temporary exclusion table for the duration of the PR 285 review. PR 285 adds the qualified Qwen3.8-Flash-Next evidence on AMD Instinct MI455X to the Wiki and is stacked on PR 278. The [maintenance guide](../../MAINTENANCE.md) requires that, during a PR review, the optimization directions and experiments not admitted be recorded by identifier, subject and reason for the review to evaluate (Public release eligibility and section 8). **This subdirectory is temporary material and is deleted in full before merge** (section 8: Remove the temporary exclusion table before publication). No Wiki page outside `review/` links to it.

The two files directly under `review/` are the PR 278 review material of the base branch, and PR 278 removes them before its own merge. Each PR keeps its table in its own place, so either PR can drop its material without touching the other's.

## Purpose

Each server in the source campaign was one aggregated SGLang TP1 instance on one MI455X GPU. This subdirectory helps reviewers check the boundary between admitted and excluded material:

- The [review list of excluded optimizations and experiments](excluded-optimizations.md) lists, by review scope and with a reason for each, the comparisons, claims, files and records not admitted, numbered Q001-Q210.
- The admitted content is in the [model navigation page](../../handoffs/by-model/qwen-3-8-flash-next/README.md), the [source ledger](../../graph/source-coverage/qwen38-mi455x.json) and the [source inventory](../../workflows/reference/reviewed-evidence.md#qwen38-flash-next-mi455x-source-increment).

## Review method

1. Source: Knowledge PR 24 of the private Infera Knowledge repository, pinned at revision `17691c0ae1e811694a8d2896c1c839937d2bb378`, the PR head after its self-review (the first version of this PR pinned `61833fa5`; see Changes in the fix rounds). It holds 16 sealed evidence records (one experiment overview record and 15 experiment records) and the experiment archive they cite. The PR also adds an A/B readout Task package and updates the serving-tuning handbook; these two parts are outside the review scope of this increment and are held for a later review (Q209, Q210).
2. Each record's comparisons, runs, controls and real-acceptance gates were read item by item and judged under the public admission rules. Only effective improvements that meet the correctness requirement, and successful diagnostic and measurement procedures, are admitted. The correctness requirement means that a real-acceptance gate covers the candidate stack, or covers a superset stack that contains the change and is stated as such. Neutral, adverse, confounded, unreproduced or ungated comparisons are not admitted; a Handoff keeps at most a one-line applicability boundary for them. The A/B readout procedure record is the one exception: it shows excluded run pairs (Q078, Q103, Q121, Q127, Q133, Q139, Q181, Q184, Q196, Q199, Q208) as examples of its readout rules, with their lever identities withheld, each with a readout verdict and no lever conclusion.
3. The admitted comparisons are published as Handoffs, as native evidence or as historical projections. SOURCE.json records each source file's pinned locator, SHA-256, size and transformation. In the Graph, each experience's description and context match the result and context of its source-ledger route row verbatim; a Handoff that holds only a diagnostic or measurement procedure is recorded as an observation row.
4. Every throughput number states its protocol boundary: InferenceX AgentX FAST (1,200 s window, one warmup per lane), timed with a simulated MTP acceptance length of 2.32 and not comparable with official 3,600 s results; correctness rests on the stated real-acceptance gate.
5. Desensitization: nodes use the aliases node-a, node-b and node-c, people are named only by role, and paths use placeholders. Following the PR 278 convention, a Knowledge source locator is a repository-relative path pinned at the reviewed revision, with the maintainer's directory published as the neutral alias `maintainer`. Run directories whose names carry a personal prefix, a host-name fragment or an internal file name use further aliases. Every such locator sets `source_path_redacted` and resolves by its content digest. The public Handoff IDs drop the private records' `pdx-` prefix, and the host-pool record is cited under the public alias `qwen38-host-pool-memory-budget`. Public fork code read during publication is cited by GitHub URL at the read commit. External leaderboard comparisons are not admitted.
6. Line locators in SOURCE.json, `summary.json` and `observations.json` are prose: `check_wiki.py --sources` verifies their paths, sizes and digests at the pinned revision, but no Handoff of this PR has a `content/result.json` with machine-checked `lines` selectors.
7. Checks: `utils/route.py build-index` and `check`, `utils/check_wiki.py`, `utils/check_wiki.py --sources` against a Knowledge checkout that holds the pinned revision, `utils/tests`, `overview/render.py --check`, the Wiki tests in `agent_sys/tests/tools`, `check_wiki.py` on a Git-rules export of the tree, and a public scan of every added and modified file.

## Counts

| Entry | Count |
| --- | ---: |
| New Handoffs | 14 |
| of which with a qualified experience (route rows) | 10 |
| of which with only a diagnostic or measurement procedure (observation rows) | 4 |
| New Graph relationships | 9 |
| Existing relationship with an added experience (`hicache-host-register-chunks`) | 1 |
| New causes | 3 |
| New experience ratings (score 3 / 2 / 1) | 10 (1 / 6 / 3) |
| New source records | 14 |
| Excluded entries | 210 (206 from the projected records, 2 private records not projected at all, 2 items of PR material held for a later review) |

## Changes in the fix rounds

1. Rebase onto the rewritten PR 278 (head `113ba3253`, 2026-12-29). Source rows were converted to the PR 278 Git-pinned form (repository-relative `maintainer/` alias paths with revision, size and redaction flag), this table was translated to English and moved from `review/*.zh-CN.md` to `review/pr-285/`, six Handoff titles gained the model and engine names (section 9.1 of the maintenance guide), and three graph texts were respaced for the prose-spacing test. Results and dispositions were not changed.
2. Self-review (2026-12-29), against the PR 272 rules and the latest PR 278:
   - Re-pinned Knowledge PR 24 from `61833fa5` to `17691c0a` and moved the adoption cutoff after it. Nine pinned files changed in between; their public projections were re-read, and the `findings.md` locator moved by 12 lines.
   - The campaign's KFD eviction share counted warmup evictions over the scored slices (corrected in the source). The A/B readout record now gives the scored-interval recount (Watch out 10), labels the campaign shares, tells new users to count the scored interval, and no longer shows the cold-start recipe pair, which the corrected count would have judged (now in Q151). The fork round-3 Handoff, its relationship and ledger row name their shares as benchmark-wall shares, and the ranking-reuse record labels its shares and corrects 0.501 % to 0.500 %.
   - The readout examples no longer name the withheld options of the eviction-origin pair and of stack B3, and Watch out 9 no longer states the outcome of the withheld clean repeat; the exception for readout examples is stated in this README and in the table header.
   - Eviction confounds are no longer attributed to co-tenants; the cause was not established.
   - Six historical Handoffs name their reusable Task, and the serving-experiment, trace-analysis, queue-residence, kernel-profiling, KernelForge and serving-smoke Task pages list the Qwen Handoffs.
   - The host-pool Handoff pins its private sealed record under the public alias, and its ID no longer uses the cap wording; all Handoff IDs drop the `pdx-` prefix.
   - The `hicache-host-register-chunks` solution is retitled "Register the HiCache host pool as one range" with a matching action and mechanism: both experiences raise the chunk so the pool is one registration.
   - Six Handoff titles name the engine; public fork code reads are cited by GitHub URL; the source inventory records the PR 24 review; two Tags lines and two run labels were aligned.
3. Rebase onto the rewritten PR 278 (head `1b081424d`, 2026-12-30). One text conflict in the source inventory was resolved by keeping PR 278's wording and this PR's added sentences, and the adoption snapshot's `original_sources` pins use PR 278's new `source` labels instead of branch names (same revisions). Results, dispositions and the Knowledge PR 24 pins were not changed.

## Delete before merge

Before merge, a final commit deletes `review/pr-285/` (this page and the exclusion table), and the PR description links the last version of the table.
