# PR 285 temporary review material

This subdirectory is the temporary exclusion table for the duration of the PR 285 review. PR 285 adds the qualified Qwen3.8-Flash-Next evidence on AMD Instinct MI455X to the Wiki and is stacked on PR 278. The [maintenance guide](../../MAINTENANCE.md) requires that, during a PR review, the optimization directions and experiments not admitted be recorded by identifier, subject and reason for the review to evaluate (Public release eligibility and section 8). **This subdirectory is temporary material and is deleted in full before merge** (section 8: Remove the temporary exclusion table before publication). No Wiki page outside `review/` links to it.

The two files directly under `review/` are the PR 278 review material of the base branch, and PR 278 removes them before its own merge. Each PR keeps its table in its own place, so either PR can drop its material without touching the other's.

## Purpose

Each server in the source campaign was one aggregated SGLang TP1 instance on one MI455X GPU. This subdirectory helps reviewers check the boundary between admitted and excluded material:

- The [review list of excluded optimizations and experiments](excluded-optimizations.md) lists, by review scope and with a reason for each, the comparisons, claims, files and records not admitted, numbered Q001-Q210.
- The admitted content is in the [model navigation page](../../handoffs/by-model/qwen-3-8-flash-next/README.md), the [source ledger](../../graph/source-coverage/qwen38-mi455x.json) and the [source inventory](../../workflows/reference/reviewed-evidence.md#qwen38-flash-next-mi455x-source-increment).

## Review method

1. Source: Knowledge PR 24 of the private Infera Knowledge repository, pinned at revision `61833fa5f2101db4a5e6a146f00f41de271a100e`. It holds 16 sealed evidence records (one experiment overview record and 15 experiment records) and the experiment archive they cite. The PR also adds an A/B readout Task package and updates the serving-tuning handbook; these two parts are outside the review scope of this increment and are held for a later review (Q209, Q210).
2. Each record's comparisons, runs, controls and real-acceptance gates were read item by item and judged under the public admission rules. Only effective improvements that meet the correctness requirement, and successful diagnostic and measurement procedures, are admitted. The correctness requirement means that a real-acceptance gate covers the candidate stack, or covers a superset stack that contains the change and is stated as such. Neutral, adverse, confounded, unreproduced or ungated comparisons are not admitted; a Handoff keeps at most a one-line applicability boundary for them.
3. The admitted comparisons are published as Handoffs, as native evidence or as historical projections. SOURCE.json records each source file's pinned locator, SHA-256, size and transformation. In the Graph, each experience's description and context match the result and context of its source-ledger route row verbatim; a Handoff that holds only a diagnostic or measurement procedure is recorded as an observation row.
4. Every throughput number states its protocol boundary: InferenceX AgentX FAST (1,200 s window, one warmup per lane), timed with a simulated MTP acceptance length of 2.32 and not comparable with official 3,600 s results; correctness rests on the stated real-acceptance gate.
5. Desensitization: nodes use the aliases node-a, node-b and node-c, people are named only by role, and paths use placeholders. Following the PR 278 convention, a Knowledge source locator is a repository-relative path pinned at the reviewed revision, with the maintainer's directory published as the neutral alias `maintainer`. Run directories whose names carry a personal prefix, a host-name fragment or an internal file name use further aliases. Every such locator sets `source_path_redacted` and resolves by its content digest. External leaderboard comparisons are not admitted.
6. Checks: `utils/route.py build-index` and `check`, `utils/check_wiki.py`, `utils/check_wiki.py --sources` against a Knowledge checkout that holds the pinned revision, `utils/tests`, `overview/render.py --check`, the Wiki tests in `agent_sys/tests/tools`, `check_wiki.py` on a Git-rules export of the tree, and a public scan of every added and modified file.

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

## Delete before merge

Before merge, a final commit deletes `review/pr-285/` (this page and the exclusion table), and the PR description links the last version of the table.
