# Source review and release evidence

**Tags** `scope:di` `goal:max-tput` `kind:workflow` `stage:all` `method:source-review` `method:packup`

The Wiki draws on the Infera Knowledge repository and authorized original
experiment packups. The [maintenance protocol](../../MAINTENANCE.md#public-release-eligibility)
defines the public collection boundary. The [task catalog](../../tasks/README.md)
records the reusable task contracts, and the [Graph](../../README.md#graph-records-and-generated-views)
contains eligible experimentally demonstrated cause/solution relationships.

## Reviewed source inventory

The historical source census covered nine task packages, two release
handoffs, seven staging handoffs, and 122 draft handoffs, plus pending review
patches. The standalone tier rows represent 130 source Handoff names.
Individual source packups can contain many experiments or overlapping
measurements.

The source main branch was checked at revision
`c38dd47afad7525dd14956b0181523c95e7a507a`. The 2026-12-21 source audit
checked all 23 Knowledge PR heads and remote branches at their recorded
revisions. The current main and active PR sources include 136 unique
formal Handoff names and 15 formal Tasks (including the calibration
capture on the PR 9 topic branch). The additional source review recovered
selected payloads and successful experiments from earlier source packups
and subsequent local project work.

| Source | Revision | Reviewed scope |
| --- | --- | --- |
| Knowledge PR 21 | `b073cf851532866561f826bb8ca62884c35a6222` | 207 DeepSeek-V4.1 vLLM PD hypothesis and observation rows. |
| Knowledge PR 23 | `304aac2b7b977c5b340b1e08a33b6ff3d4d75bb4` | 654 GLM-5.2 vLLM and SGLang PD hypothesis and observation rows. |
| Knowledge PR 9 | `961cb6e629f5218720495052e93ced7fed6fca3d` | Calibrated profiling capture-mode Handoff on the merged topic branch. |
| Knowledge PR 22 | `3a34d35b9e25c3e924d498ea5180d4f61a4cc046` | DeepSeek-V4.1 C320 worked example for the decode kernel optimization workflow and operator evidence. |
| Original Muse experiment packups | Recorded source file digests and run identifiers | 219 distinct SGLang and 87 distinct vLLM serving run records reviewed from the original experiment collection. |
| Original GLM-5.2 experiments | Recorded source file digests and run identifiers | Reviewed 42 named packups and 61 teammate study directories; 224 distinct scored payloads after exact digest deduplication. |
| Original DeepSeek-V4.1 experiments | Recorded source file digests and run identifiers | Reviewed 13 named and one rolling packup, 73 distinct November/December SGLang ledger observations, 129 early vLLM observations, and later vLLM study evidence through December 18. |
| Original Kimi and related deployment/tool experiments | Recorded source file digests and run identifiers | Selected successful native deployment, capacity, host-cache, stability and diagnostic evidence together with independently validated reusable tools. |

Reviewed source material includes successful execution, independent controls,
diagnostic observations, proposed changes and unsuccessful attempts. The
public collection preserves the successful optimization evidence, necessary
controls, and proven reusable procedural outputs. The
[release eligibility review](../../MAINTENANCE.md#public-release-eligibility)
records omitted items and their disposition reasons. The full original
experimental evidence is retained in its source workspace or private
Knowledge repository.

## Muse original experiment audit

The authorized original Muse packups contained 306 distinct serving run
records (219 SGLang and 87 vLLM). The review reconciled identities against
the published Handoffs and source decisions, then examined the measured
comparison and applicable correctness evidence.

| Run disposition | Count |
| --- | ---: |
| Qualifying positive candidate runs | 7 |
| Required control runs | 7 |
| Successful diagnostic or operational acquisition records | 5 |
| Corroborating exact-metadata repeats | 2 |
| Withheld runs | 285 |
| Total | 306 |

The [accepted-run census](../../graph/source-coverage/muse-accepted-runs.json)
identifies all 21 selected or supporting run records and links their
public evidence projections. Two accepted public InferenceX sweep rows
and four exact vLLM PR-validation runs are separate from this original
306-run census. Independently validated operator and CPU microbench
evidence and the successful calibrated Capture-mode profiling Handoff
also enter the collection at their actual measured scopes. The
[Muse source ledger](../../graph/source-coverage/muse-qualified-original.json)
links these results to the relevant relationships and Handoffs. The later
review verified all 306 original run hashes. Two additional live off-node
records outside this packup census were an invalid candidate and its
control, and remain excluded from the admitted run inventory. Review
counts for source records and individual serving runs use different
units because one source relationship can use multiple run controls
or diagnostic records.

The [current coverage report](../../graph/coverage.md) is generated from the
canonical public entries and source review ledgers. Handoff projections
identify the original source revision or file digest, scope, and relevant
publication transformations. Private runtime dependencies, large tensor and
trace captures, host identity, credentials and unavailable external inputs
are handled at their affected record.

## Find new source material

Start with the first entry in [versions.json](../../versions.json). Its
`timestamp` is the latest UTC cutoff, and `knowledge_prs` lists all private
Infera Knowledge PR numbers whose material the guide has adopted through that
revision. An open PR can contribute selected eligible evidence.

1. Compare each source file's last Git revision date with `timestamp`.
   Use `git log -1 --format=%cI <source-ref> -- <path>` in the knowledge
   repository and compare both dates in UTC. Review newer changes on main
   and in previously adopted PRs.
2. Review PRs whose numbers are absent from `knowledge_prs`, including open
   proposals with older files. Apply the public release eligibility and
   publication checks before adopting material from them.
3. For authorized original experiment packups, inventory original run
   identities and source file digests. Compare with source locators and
   identities already represented in Handoffs or relationship experiences.
   Classify independently validated positive experiments and necessary
   controls, verified diagnostic outputs, duplicate evidence, and
   material requiring exclusion or further evidence.
4. Review the excluded items as new qualifying evidence becomes available.
   After review, prepend a new UTC cutoff with the complete current set of
   adopted PR numbers. Add PRs that contributed eligible material; remove a
   previously adopted number only when its adopted material has been retired.
   Preserve the earlier entries as history.
