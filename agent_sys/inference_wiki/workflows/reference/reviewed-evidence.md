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
revisions. At that audit, main and the active PR sources included 136 unique
formal Handoff names and 15 formal Tasks (including the calibration
capture that PR 9 merged outside main). The 2026-12-29 review of Knowledge
PR 24 re-checked main (unchanged at that revision since 2026-12-04) and
the heads of PRs 3-23 (none updated after 2026-12-14). The additional source review recovered
selected payloads and successful experiments from earlier source packups
and subsequent local project work.

| Source | Revision | Reviewed scope |
| --- | --- | --- |
| Knowledge PR 21 | `b073cf851532866561f826bb8ca62884c35a6222` | 207 DeepSeek-V4.1 vLLM PD hypothesis and observation rows. |
| Knowledge PR 23 | `304aac2b7b977c5b340b1e08a33b6ff3d4d75bb4` | 654 GLM-5.2 vLLM and SGLang PD hypothesis and observation rows. |
| Knowledge PR 9 | `961cb6e629f5218720495052e93ced7fed6fca3d` | Calibrated profiling capture-mode Handoff at the PR 9 merge commit. |
| Knowledge PR 22 | `3a34d35b9e25c3e924d498ea5180d4f61a4cc046` | DeepSeek-V4.1 C320 worked example for the decode kernel optimization workflow and operator evidence. |
| Knowledge PR 24 | `17691c0ae1e811694a8d2896c1c839937d2bb378` | Qwen3.8-Flash-Next MI455X sealed evidence records and the campaign archive files they cite; see the [source increment](#qwen38-flash-next-mi455x-source-increment). |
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

## GLM-5.2 and DeepSeek-V4.1 expert source increment

The first expert expansion reviewed contributor's original experiment records,
along with the already adopted Knowledge PRs 21 and 23.

| Experiment records | Pinned original revision | Tracked experiment file entries |
| --- | --- | ---: |
| GLM-5.2 historical SGLang | `14e2a7a82ec858c372907bea3a447ac414954c89` | 11,599 |
| GLM-5.2 vLLM and SGLang-main | `2c533079afd3052fae4b667cfc9515dcbc9cdd44` | 5,267 |
| DeepSeek-V4.1 Flash vLLM | `0462ce11e53aa923bf0ff7bae19e6c140f1f1f34` | 5,105 |

The `original_sources` of the current [versions.json](../../versions.json)
entry pins the same three revisions, with these labels as `source`.

The census covers 21,971 tracked `contributor/` file entries and 17,630 distinct
Git blobs. The 207 DS and 654 GLM source-research rows were reconciled with
their existing Wiki dispositions. The historical GLM revision supplies the
earlier SGLang material cited by Knowledge PR 23. The two current revisions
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

The [GLM-5.2](../../graph/source-coverage/glm52-expert-evidence.json) and
[DeepSeek-V4.1 Flash](../../graph/source-coverage/dsv41-expert-evidence.json) ledgers
contain the admitted run identities, qualified observations, exact source
revision and digest, and links to the existing or new relationships and
canonical Handoffs. The [recovery inventory](../../graph/missing-handoffs.json)
tracks measured effective experiences whose complete original deployment
or Handoff remains unavailable. Later Knowledge contributions may contain
the same experiments. Resolve their source identities and digests before
adding a new experience rating.

## Qwen3.8-Flash-Next MI455X source increment

Knowledge PR 24 archives one Qwen3.8-Flash-Next AgentX campaign on AMD
Instinct MI455X. Each server was one aggregated SGLang TP1 instance on one
GPU. Throughput runs used the InferenceX AgentX FAST protocol with
simulated MTP acceptance for timing; real-acceptance gates supply the
correctness evidence for the qualified experiences, and the diagnostic
records make no correctness claim.

| Source | Revision | Reviewed scope |
| --- | --- | --- |
| Knowledge PR 24 | `17691c0ae1e811694a8d2896c1c839937d2bb378` | 16 sealed evidence records (one case record and 15 experiment records) and the campaign archive files they cite; the PR's A/B readout Task package and its serving-handbook update are held for a later review. |

The review read each record's comparisons, runs, controls and
real-acceptance gates together with the archive files they cite. The
[Qwen3.8-Flash-Next MI455X ledger](../../graph/source-coverage/qwen38-mi455x.json)
pins the 401 distinct private files named by the published source
manifests with their digests and sizes; identifying paths use portable
aliases. The manifests pin the locators of these files at the same
revision, with the maintainer's directory published as `maintainer`, and
`check_wiki.py --sources` resolves each one by its content digest in a
Knowledge checkout that holds the revision.

| Disposition | Count |
| --- | ---: |
| Handoffs with a qualified experience | 10 |
| Handoffs with a diagnostic or measurement procedure | 4 |
| Records withheld in full | 2 |
| Withheld comparisons, claims and files of the published records | 206 |
| Other PR material held for a later review (Task package, handbook update) | 2 |

The ten experiences belong to nine new relationships and to the existing
`hicache-host-register-chunks` relationship. The two withheld records are
the campaign case record, whose only comparison is historical, and a
collection of negative, neutral and operator-only lever results. Withheld
items are counted per comparison, claim or file, not per run.

## Find new source material

Start with the first entry in [versions.json](../../versions.json). Its
`timestamp` is the latest UTC cutoff, and `knowledge_prs` lists all private
Infera Knowledge PR numbers whose material the guide has adopted through that
revision. An open PR can contribute selected eligible evidence. Its
`original_sources` pins each adopted set of original experiment records at the
reviewed `revision`, with a `source` label.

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
   material requiring exclusion or further evidence. For each pinned
   original revision, list the newer commits of the same experiment records with
   `git log --format='%h %cI %s' <revision>..<source-ref> -- <cited paths>`.
   Review corrections to cited files against the records that cite them,
   then pin the reviewed revision in the new entry.
4. Review the excluded items as new qualifying evidence becomes available.
   After review, prepend a new UTC cutoff with the complete current set of
   adopted PR numbers. Add PRs that contributed eligible material; remove a
   previously adopted number only when its adopted material has been retired.
   Preserve the earlier entries as history.
