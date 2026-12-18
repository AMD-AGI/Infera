# Source review and pending evidence

**Tags** `scope:di` `goal:max-tput` `kind:workflow` `stage:all` `method:source-review` `method:packup`

This edition is based on the original Infera Knowledge tasks, handoffs and
pending review patches. The [task catalog](../../tasks/README.md)
records the preserved task names and contracts. The
[graph](../../graph/README.md) records cause/solution relationships, diagnostic methods and scoped
experiences. Review ledgers preserve source observations and held material. Every
portable package retains its executable shape and validation scope.

The source census covered nine task packages, two release handoffs,
seven staging handoffs and 122 draft handoffs, plus the pending review
patches. The standalone and bundled copies overlap. The archive keeps an
original evidence ID even when only selected parts are portable. The source
`release` tier means a record passed upstream review. Sealed means a
particular content digest passed its attached validators. Record both.

| Source family | Promoted route and retained boundaries |
| --- | --- |
| GLM-5.2 SGLang PD and tuning methods | [Serving workflow](../serving-optimization/README.md) and [historical PD evidence](../../handoffs/_pd-archive/README.md), plus the [optimization history](../../handoffs/glm-5-2/glm52-case-study/README.md). Simulated acceptance, directional results, negative results and real-acceptance failures are separate observations. |
| Router affinity release proposal | [Router and engine cache-state mismatch](../../handoffs/deepseek-v4-1-flash/pdx-router-prefill-affinity/README.md), including the pending proposal's router-cold/engine-warm and first-burst controls. |
| DeepSeek-V4.1 pending release series | [Five original tool and operator evidence extracts](../../tasks/TOOLS.md). Tool, event attribution, exact-shape harvest, workset and Forge runs preserve their original inputs and historical validation scope. |
| Aggregated SGLang and vLLM series | [Aggregation evidence](../../handoffs/by-model/muse-spark-open/README.md). Separately record colocated cache reuse, public operating-point data and exact or approximate engine substitutions. |
| AgentX and research reporting | [Experiment review](../../tasks/agentx_experiment_review/README.md), [research report](../../tasks/research_report_task/README.md) and [evidence-backed Web example](../../handoffs/muse-spark-open/muse-web-report/README.md). |
| Auxiliary knowledge | Environment demonstration, runtime adapters and duplicate mirrors serve their original repositories. Their specialized approach appears in the relevant run checks and tool references. |

Private runtime dependencies, raw large tensor and trace captures, host
identity, external credentials and unverifiable external payloads are
handled at the affected record. A public reader can see which metrics,
code and configuration actually survive and what an independent measured
reproduction still needs. Record changes to a package's review grade by
running the validator on its exact published content.

## DeepSeek-V4.1 C320 methodology revision

Knowledge PR 22 contributed the medium-concurrency SGLang decode workflow,
with selected evidence for the baseline, workload shape selection, workset
cross-check, serving reintegration and AKLR. The Wiki distills the source
task boundaries and promotion decisions into the
[native C320 workflow](../dsv41-c320-decode-kernels/README.md). Original
comparisons retain their historical controls, fixture and hardware limits.

## December 18 source review

The source main branch was checked at revision
`c38dd47afad7525dd14956b0181523c95e7a507a`. Its available Task and
Handoff census is recorded above. The source review also covered the
following open proposals at their checked revisions.

| Knowledge PR | Revision | Review scope |
| --- | --- | --- |
| 21 | `b073cf851532866561f826bb8ca62884c35a6222` | 207 DeepSeek-V4.1 vLLM PD hypothesis and observation rows. |
| 23 | `304aac2b7b977c5b340b1e08a33b6ff3d4d75bb4` | 654 GLM-5.2 vLLM and SGLang PD hypothesis and observation rows. |

The [new review ledger](../../graph/source-coverage/new-reviews.json)
accounts for all 861 rows. It retains the original row identity, reviewed
source revision and scoped evidence. Of these, 320 connect to relationships,
496 are diagnostic or supporting observations, 42 repeat evidence and 3
remain held for publication or benchmark-eligibility questions. The
corresponding record explains each disposition. The relationship review
includes scoped negative experiments and actionable untested proposals. These reviews provide narrative source evidence; original
raw run artifacts are required for a new reproducible Handoff.

Four independently archived Muse records now have direct public Handoff
projections, including the calibrated TP4 profile associated with Knowledge
PR 9 and three TP8 comparison packages. Their CPU archive replays passed.
The [previously held ledger](../../graph/source-coverage/previously-held.json)
accounts for all seven previously held source names. The environment smoke
and adapter materials (PRs 1 and 6) remain in their original project scopes.
The private Qwen sampler workset duplicates an existing public example.

The original source review classifications remain reproducible through
the [legacy source ledger](../../graph/source-coverage/legacy-corpus.json)
and its versioned source snapshots. The [current coverage report](../../graph/coverage.md)
is generated from the canonical records and ledgers.

## Find new source material

Start with the first entry in [versions.json](../../versions.json). Its
`timestamp` is the latest UTC cutoff, and `knowledge_prs` lists all
private Infera Knowledge PR numbers whose material the guide has adopted
through that revision. An open PR can contribute selected evidence.

1. Compare each source file's last Git revision date with `timestamp`.
   Use `git log -1 --format=%cI <source-ref> -- <path>` in the knowledge
   repository and compare both dates in UTC. Review newer changes on
   main and in previously adopted PRs.
2. Review PRs whose numbers are absent from `knowledge_prs`, including
   open proposals with older files. Apply the same evidence selection and
   publication checks before adopting material from them.
3. After reviewing the source changes, prepend a new entry. Record the UTC
   cutoff for that review and carry forward the cumulative PR list, adding
   only PRs that contributed material. Keep the earlier entries as history.

## Check the Forge timing boundary

**Tags** `scope:di` `goal:max-tput` `kind:workflow` `stage:d` `bottleneck:kernel` `method:workset` `method:kernel-forge` `model:deepseek-v4-1-flash`

A pending workset/Forge documentation change records two mHC traps. In the
first, the harness concatenated an output tuple inside the timed region.
The 2–4× search KEEPs removed the copy. The engine kernel was unchanged
in the candidate diffs. After zero-copy baseline packing, the bare baseline
was 0.35 ms versus about 0.4 ms in-model. In the second, the driver loaded the
baseline because a hand-built layout omitted the recognized workset path
or implementation override. The run spent two hours on noise-level
1.01–1.02× KEEPs. Some other search scores failed workset reproduction or
Triton compilation on one shape.

Reproduce the baseline on the same shape and GPU with and without harness
packing. Then force a harmless observable change to the candidate path and
confirm the gated trial reads it. Recompute correctness and timing with the
workset's own entrypoints and compare with the in-model span.
[Source workset task](../../tasks/operator_workset_extraction/README.md) ·
[Source Forge task](../../tasks/kf_kernel_optimization/README.md)

## Stagger the baseline anchors

**Tags** `scope:di` `goal:max-tput` `kind:workflow` `stage:d` `bottleneck:kernel` `method:measurement` `method:kernel-forge` `model:deepseek-v4-1-flash`

In one DeepSeek-V4.1 Flash campaign, four simultaneous starts on separate
GPUs of the same MI355X node skewed 3 of 8 pristine anchors by 1.6–2.7×.
For the bf16 decode example, the skewed 0.0455 ms anchor was 0.017 ms when
repeated alone. The slow anchor inflated an unchanged warm result to
2.40×. Host or JIT contention was plausible, with the actual mechanism
unresolved in the proposed note.

Start subsequent campaigns after the previous logs its measured anchor.
Compare each anchor with the independent, pre-campaign workset run and
record readiness, startup overlap and variance. Redo an outlier anchor
before comparing candidate ratios.
[Forge task and historical cases](../../tasks/kf_kernel_optimization/README.md)

## Record served shapes

**Tags** `scope:di` `goal:max-tput` `kind:workflow` `stage:d` `bottleneck:kernel` `method:profiling` `method:workset` `model:deepseek-v4-1-flash`

A draft note separates the served timing trace from the operator shape
capture. The cited PD trace lacked input dimensions under graph replay.
The recorded workset therefore took hot-path shape cases from in-process
captures. Preserve this provenance as a limitation. For a new serving optimization,
capture rank-local live shape histograms using supported shape recording or
operator hooks, join with graph-on timings and verify replay modes. Run a
light instrumented trial to check whether recording changes the shape
population or graph regime before collecting all ranks.
[Profiling package](../../tasks/kernel_profiling/README.md) ·
[Calibrated served trace](../../tasks/calibprof_server_profile/assets/examples/dsv41-calibprof-c320-decode/README.md)
