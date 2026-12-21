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
`c38dd47afad7525dd14956b0181523c95e7a507a`. The source analysis also
reviewed open Knowledge PRs 21 and 23 at their checked revisions.

| Source | Revision | Reviewed scope |
| --- | --- | --- |
| Knowledge PR 21 | `b073cf851532866561f826bb8ca62884c35a6222` | 207 DeepSeek-V4.1 vLLM PD hypothesis and observation rows. |
| Knowledge PR 23 | `304aac2b7b977c5b340b1e08a33b6ff3d4d75bb4` | 654 GLM-5.2 vLLM and SGLang PD hypothesis and observation rows. |
| Knowledge PR 9 | `961cb6e629f5218720495052e93ced7fed6fca3d` | Calibrated profiling capture-mode Handoff on the merged topic branch. |
| Knowledge PR 22 | `3a34d35b9e25c3e924d498ea5180d4f61a4cc046` | DeepSeek-V4.1 C320 worked example for the decode kernel optimization workflow and operator evidence. |
| Original Muse experiment packups | Recorded source file digests and run identifiers | 219 distinct SGLang and 87 distinct vLLM serving run records reviewed from the original experiment collection. |

Reviewed source material includes successful execution, independent controls,
diagnostic observations, proposed changes and unsuccessful attempts. The
public collection preserves the successful optimization evidence, necessary
controls, and proven reusable procedural outputs. The
[release exclusion table](../../review/excluded-optimizations.zh-CN.md)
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
links these results to the relevant relationships and Handoffs. Review
counts for source records and individual serving runs use different
units because one source relationship can use multiple run controls
or diagnostic records.

The [current coverage report](../../graph/coverage.md) is generated from the
canonical public entries and source review ledgers. Handoff projections
identify the original source revision or file digest, scope, and relevant
publication transformations. Private runtime dependencies, large tensor and
trace captures, host identity, credentials and unavailable external inputs
are handled at their affected record.

## GLM-5.2 and DeepSeek-V4.1 expert source increment

The first expert expansion reviewed llying's original experiment branches,
along with the already adopted Knowledge PRs 21 and 23.

| Source branch | Pinned original revision | Tracked experiment file entries |
| --- | --- | ---: |
| GLM-5.2 historical SGLang | `14e2a7a82ec858c372907bea3a447ac414954c89` | 11,599 |
| GLM-5.2 vLLM and SGLang-main | `2c533079afd3052fae4b667cfc9515dcbc9cdd44` | 5,267 |
| DeepSeek-V4.1 Flash vLLM | `0462ce11e53aa923bf0ff7bae19e6c140f1f1f34` | 5,105 |

The census covers 21,971 tracked `llying/` file entries and 17,630 distinct
Git blobs. The 207 DS and 654 GLM source-research rows were reconciled with
their existing Wiki dispositions. The historical GLM branch supplies the
earlier SGLang material cited by Knowledge PR 23. The two current branches
also supply 322 changed experiment paths after the draft review anchors.
The source inventory identifies aliases between original test records and
subsequent reports, and distinguishes run-directory counts from independent
experiments. Selected positive evidence and diagnostic datasets were
inspected against their actual original artifacts and later corrections.

The follow-up review checked all 91 gain-attribution entries in the two
Knowledge reports and each of the 189 previously excluded positive or
partially supported source rows. Review component, capacity, latency,
correctness and stability effects at their demonstrated scope. The specific
admitted relationships and supporting observations are recorded in the
current evidence ledger, together with their measurement boundaries.

The [original expert evidence ledger](../../graph/source-coverage/llying-original.json)
contains the admitted run identities, qualified observations, exact source
revision and digest, and links to the existing or new relationships and
canonical Handoffs. The [recovery inventory](../../graph/missing-handoffs.json)
tracks measured effective experiences whose complete original deployment
or Handoff remains unavailable. Later Knowledge contributions may contain
the same experiments. Resolve their source identities and digests before
adding a new experience rating.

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
   After review, prepend a new UTC cutoff and carry forward the cumulative
   adopted PR numbers, adding PRs that contributed eligible material.
   Preserve the earlier entries as history.
