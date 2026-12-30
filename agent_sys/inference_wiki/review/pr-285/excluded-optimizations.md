# Review list of excluded optimizations and experiments (temporary PR 285 review material)

The public Wiki admits optimizations that actual experiments verified, that deliver an effective gain and that meet the corresponding correctness requirements, together with their necessary controls and verified diagnostic and measurement procedures. This list gives the comparisons, claims, files and records of the Qwen3.8-Flash-Next MI455X increment (Knowledge PR 24, revision `17691c0a`) that are not admitted into the public knowledge, with the reason for each. The complete original records remain in the private Knowledge repository.

This list serves only the PR review and source tracing and is deleted before merge (section 8 of the [maintenance guide](../../MAINTENANCE.md)). IDs run consecutively from Q001 through the whole table; except for the last two sections, each review scope corresponds to one private sealed record and its public Handoff. An admitted Handoff can still keep a one-line applicability boundary, but it does not show the results of an excluded comparison. The one exception is the A/B readout procedure record, which shows some excluded run pairs, with their lever identities withheld, as examples of its readout rules, each with a readout verdict and no lever conclusion; the rows concerned say so. Each section heading is the public Handoff ID; the private sealed record carries the same name with the `pdx-` prefix, except for `qwen38-host-pool-memory-budget`, whose record name is not published. This table follows the same desensitization rules as the public content: nodes use aliases, people are named only by role, and external leaderboard comparisons are named only by category. The IDs and rows are those of the earlier Chinese version of this table, translated line by line and then updated in the fix rounds listed in this directory's README (Q061, Q127, Q147, Q151, Q178, Q181, Q196, Q204 and Q209 in the self-review); Q048 names the current redaction marker. For the review method, see [this directory's README](README.md).

| Review scope | Entries |
| --- | ---: |
| qwen38-qsa-cut-alignment-fix | 12 |
| qwen38-hicache-host-register-chunk | 10 |
| qwen38-hc-mix-threshold | 14 |
| qwen38-checkpoint-level3 | 14 |
| qwen38-spf-pdi-scheduling | 15 |
| qwen38-host-only-mamba-ckpt | 17 |
| qwen38-fp8-qsa-indexer | 12 |
| qwen38-forge-kernels | 17 |
| qwen38-fork-stack-adoption | 18 |
| qwen38-spf-rank-reuse | 15 |
| qwen38-ab-readout-protocol | 11 |
| qwen38-baseline-sweep | 16 |
| qwen38-concurrency-c384 | 20 |
| qwen38-host-pool-memory-budget | 15 |
| Private records not projected | 2 |
| Knowledge PR 24 material held for a later review | 2 |
| Total | 210 |

## qwen38-qsa-cut-alignment-fix

Public Handoff: [qwen38-qsa-cut-alignment-fix](../../handoffs/qwen-3-8-flash-next/qwen38-qsa-cut-alignment-fix/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q001 | Comparison `adm128-to-adm160-no-fix` (+1.64 %, matched single runs; admission 160 run sw4) | Superseded by the fix and small; all single runs. The Handoff's Limitations keep only a one-line boundary note. |
| Q002 | Comparison `adm128-to-adm192-fix1-same-gpu` (+4.79 %) | One pair of runs about 4 hours apart, with two settings changed at once; the n=2 against n=3 comparison carries the directional context. |
| Q003 | Comparison `pr63-first-head-vs-page-grid` (+1.14 %, the PR's first head acf2c71cf4, run pr60307) | Different GPUs, directional only; the same-GPU check of the merged head is published instead. The run's stability (0 faults, 284 lines with KV >= 0.99) and its gate are kept. |
| Q004 | The diff of the first local patch (fix1) and its rule "align every cut to the page grid" as the recommended remedy | It failed two existing PrefillAdder CPU tests; the recommended remedy is the merged PR's rule; the diff carries contributor-specific log markers. |
| Q005 | Scores of the base-tree fault windows (sw3, dbg1, dbg2) and of other runs (c160 and c256 of the admission-128 sweep) | Invalid, diagnostic only, or outside this record's admitted scope. |
| Q006 | The c224 / admission 224 result (-13 %) and the claim "above c192 device KV becomes the bottleneck" | A different comparison outside this record's admitted scope (see the concurrency-regime record). |
| Q007 | The post-fix reading of the binding stage (per-user decode speed on a prefill-dominated GPU timeline) | No admitted measurement in this record supports that reading. |
| Q008 | Edges of the private record tree (depends-on / enables / feeds / related links to other private records) | The public summary uses an empty edge list by design. |
| Q009 | Incident, finding and decision identifiers from the ledger, references to the mission brief and the PR description, and kit README paths | Internal source information; listed in SOURCE.json only as source-only rows without the identifiers. |
| Q010 | Core-dump incident details (free space on the shared root disk, deletion of the dumps) | Site details; the pitfall (disable core dumps) is kept. |
| Q011 | Host software versions of node-a (host ROCm, amdgpu driver) and host-sharing details | Not needed for reproduction; device information is limited to the public product description. |
| Q012 | Sealed-record metadata (META.astk.json, manifest.yaml, validation.yaml) and the sealed copy of check.py | Private packaging metadata; the public trusted replay kit replaces these replay files. |

## qwen38-hicache-host-register-chunk

Public Handoff: [qwen38-hicache-host-register-chunk](../../handoffs/qwen-3-8-flash-next/qwen38-hicache-host-register-chunk/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q013 | Comparison `h298-to-h450-chunk512-n3` (+1.54 %) | One candidate run, inside the 5.5 % spread of the admission-192 replicates (neutral); no performance claim under the public disposition. |
| Q014 | Comparison `h298-to-h450-chunk512-pair` (+0.80 %, the pair at decision time) | Same boundary as the n=3 comparison: one candidate run, inside the replicate spread. |
| Q015 | Comparison `h298-to-h450-node-c-crosscheck` (+4.86 %) | Confounded: different GPUs, about 4 hours apart, the node's first cold-started server and a logging-only diagnostic tree; derived during review, not a comparison made in the experiment. |
| Q016 | Retention effects of the 450 GB pool (total hits +0.6 pp, recompute -7.5 %, device-hit and host-hit input, load-back, decode passes) | A single-run pool-capacity effect rather than an effect of the setting; not part of the admitted stability procedure. |
| Q017 | Scores of the retry run (383,130) and of the invalid crashed run (291,175) | No score claim; the crashed run failed the error-rate check. |
| Q018 | Zero-hit request classes and later-turn excess cuts (7.2M down to 5.5M tokens) | Analysis in the experiment notes addressing a different question (the prefix-cache shortfall). |
| Q019 | Per-GPU host-memory budget figures of HiCache 450 | Handed to the host-pool split record; only one neutral applicability sentence is kept here. |
| Q020 | User decisions (adoption, local patch policy, HiCache servers per node) | Internal process; only the fact that later software stacks kept the setting is published. |
| Q021 | The sealed record's native summary.json (runs and score comparisons), its check.py copy and the packaging metadata | The historical projection holds no score comparison; the packaging metadata is private. |
| Q022 | Host-sharing details and kit paths of the run environment | Site details. |

## qwen38-hc-mix-threshold

Public Handoff: [qwen38-hc-mix-threshold](../../handoffs/qwen-3-8-flash-next/qwen38-hc-mix-threshold/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q023 | Comparison `hc256-cross-node-sample` (the same candidate on node-b against the node-c candidate pair, +3.94 %) | A node offset compounded with several confounds (node, concurrent load, the compiled module below 256 rows), not a lever effect; only a one-line boundary note without numbers is kept. |
| Q024 | The first single-run readout (+4.65 %, one candidate run against the control pair) | Superseded by the two admitted comparisons built on the same runs. |
| Q025 | The two-line patch files (the sealed record's hc_mix_prefill_min_rows.diff, the archive's fix1hc_hyperconnection.diff) | They read a local environment variable whose name contains a user name; the README describes the change instead (constant 2048 changed to 256) rather than publishing a desensitized diff that would not apply directly. |
| Q026 | The name of the local threshold environment variable | Contains a user name; written as `<local knob>`. |
| Q027 | A later software stack's gate (GSM8K 0.9780/0.9773, needle 50/50) as evidence for this lever | On that stack the decode rows are handled by the Gluon mix and the KernelForge up kernel, so hc_mix_prefill cannot be validated on its own; the exact stack's gate is used instead. |
| Q028 | The port of the threshold to fork head 318e07c8 and to the later s5 / s5f / s5x stacks (including the 615,527 result) | Belongs to other records; the threshold was not measured as a lever on its own on those stacks. |
| Q029 | The HC serving share of a later stack at c256 (12.2 %) | Different concurrency and software stack; not needed by the admitted comparisons. |
| Q030 | The eager, no-autotune and Triton-template-only arms of the microbenchmark (the template arm failed to compile) and the 768-row kernel split figures | Not part of the decision basis; only the compiled arm actually served (autotune) and hc_mix_prefill are published, and the fusion is described only qualitatively. |
| Q031 | Inductor cache keys, entry names (rn, f7, id), container names, cache paths and write timestamps | Local identifiers; the modules are labeled A, B and C by role. |
| Q032 | Details of co-tenant activity on the nodes (a teammate's microbenchmark, a colleague's containers, other users' jobs) | People and infrastructure details, relevant only to the excluded cross-node sample. |
| Q033 | The failed first gate attempt (an I/O error while the evaluation client read the shared model directory) | An operations event unrelated to the result; the retry produced the published gate. |
| Q034 | Launcher internals (the environment-variable allowlist, a one-line patch context lost during porting) | Internal tooling; condensed into one pitfall (confirm the value in each server environment). |
| Q035 | Edges to the private overview record and related private records; the disposition chain to later scheduler, MTP-depth and concurrency-sweep runs | The public projection's edges are empty; the later runs belong to other records. |
| Q036 | References to the private experiment ledger, the mission log and run labels of the engine-kit topic reports | Internal process records; SOURCE.json cites the same facts in the packup files and topic reports by path and digest instead. |

## qwen38-checkpoint-level3

Public Handoff: [qwen38-checkpoint-level3](../../handoffs/qwen-3-8-flash-next/qwen38-checkpoint-level3/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q037 | Comparison `level3-uncapped` (level 3 without `--mamba-max-states-per-path`, -16.44 %) | Adverse result; only a boundary note without numbers is kept (the explicit cap is part of the qualified setting). |
| Q038 | Comparison `level2-state-cost-eviction` (-0.57 %) | Neutral, and not run concurrently with the control; boundary note only. |
| Q039 | Comparison `level3-cap1-under-s1` (+0.34 %) | Neutral; boundary note only; cap 2 is kept. |
| Q040 | Shortfall-split rows and queue / TTFT figures of the uncapped and state_cost runs | Belong to excluded comparisons. |
| Q041 | A second-hand upstream result of level 3 against level 2, measured at c24 on other hardware | External leaderboard comparison; numbers from other hardware are not admitted. The workload condition is stated instead (a stranded-dominated shortfall at c192 with HiCache 450 GB). |
| Q042 | Runs on the later scheduler stack (s1, s1r, s1cap1) and their configurations | Belong to the excluded cap-1 comparison and to the scheduler record; they appear only as replicate spread in the noise context. |
| Q043 | The logging-only admission-match patch and its join script | Contains local log markers with a user name and local path conventions; the procedure is described in the README. |
| Q044 | The idea of exempting depths <= 64k from the cap (not run) | An untested idea; only the mechanism observation of the residual misses is published. |
| Q045 | The baseline offset of the same level 2 configuration between node-a and node-c | A cross-node comparison, not a lever result. |
| Q046 | The server commands of the final c384 pair, which still carry level 3 and cap 2 | Belong to a later record; the packup statement that later reference stacks keep level 3 and cap 2 is used instead. |
| Q047 | A delta derived from the replicate alone (+4.92 %) | Not an admitted comparison; covered by `level3-pair-vs-level2`. |
| Q048 | The run directory name of the later-stack gate | Carries a person's name prefix; aliased as `gate-later-stack` in SOURCE.json with `source_path_redacted` set. |
| Q049 | The engine-difference topic report that the sealed record cites for the checkpoint semantics | Its directory name points to an external platform; the code locations were re-read and cited directly on the public fork 5dbbffb024 instead. |
| Q050 | Edges to the private overview record and related private records; ledger and mission-brief references (decision times, KV-edge variability notes) | The public projection's edges are empty; internal process records are not cited. |

## qwen38-spf-pdi-scheduling

Public Handoff: [qwen38-spf-pdi-scheduling](../../handoffs/qwen-3-8-flash-next/qwen38-spf-pdi-scheduling/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q051 | Comparison `s1-bundle-c192`: shortest-prefill-first + interval 6 / min-bs 44 + receive interval 1 at c192 against the fcfs reference (matched, +3.40 %) | The exact c192 bundle stack never had a real-acceptance gate (the scheduler settings were gated only on neighboring stacks); about 70 % of the FAST-window gain came from the client's gated-lane burst in minute 5 (about +1.3 % in the steady window). |
| Q052 | Comparison `spf-alone-c192` (shortest-prefill-first without the interval, -3.01 %) | An adverse directional arm; the candidate ran on another GPU of the same node. |
| Q053 | Comparison `pdi6-without-spf-c192` (interval 6 + receive interval 1 under fcfs, -0.03 %) | A neutral directional arm on another GPU. |
| Q054 | Comparison `pdi10-on-s1-c192` (+4.33 %) | A single run on another GPU whose run directory was not archived (the value comes only from the run ledger); its stack was not gated. |
| Q055 | Comparison `pdi10-vs-pdi6-s5f-c288` (+2.16 %) | Cross-GPU confound (interval 6 on gpu1, interval 10 on gpu0, which later read about 0.7 % higher with the same configuration); the interval-10 pair spread 2.6 %. |
| Q056 | Comparison `pdi8-vs-pdi6-s5f-c288` (matched, +2.96 %) | Interval 8 had one run; no real-acceptance gate ran interval 8 on the s5f stack (its gates are interval 6 under HiCache 200 and interval 10). |
| Q057 | Comparison `pdi8-vs-pdi10-s5x-c288` (+1.10 %) | Inconclusive: single runs, inside the FAST noise of a timing-changing scheduler A/B. |
| Q058 | Comparison `pdi10-vs-pdi8-s7-c288` (+0.46 %) | Inconclusive: the same GPU but different code trees (the gated port against the exact PR head), inside the noise. |
| Q059 | The c192 steady-window and per-minute burst analysis (prefill passes per second, tokens and sequences per pass, single-sequence share, decode iterations, the minute-5 burst view, TTFT and interactivity of the bundle) | Second signals of the excluded comparison `s1-bundle-c192`. |
| Q060 | Mechanism analysis of interval 10 on the s5f stack at c288 (full 16k-token passes, decode batch 153 -> 123, ITL 28.5 -> 21.7 ms, flat qps, longer completed requests) | Belongs to the excluded cross-GPU comparison `pdi10-vs-pdi6-s5f-c288`. |
| Q061 | Interval 15 against 10 on the final stack at c384 (888,517 against 917,617, decode token rate -4.83 %) | Cross-referenced to the rejected-levers record; an adverse result. The campaign called it eviction-confounded (1.09 % against 0.009 % under its warmup-inclusive share); on the scored interval the shares were 0.005 % and 0.009 %. |
| Q062 | Real-acceptance gates on neighboring stacks (the HC stack without scheduler settings 0.9818; the host-only tree with the interval-6 bundle 0.9773 at concurrency 32; s5f interval 6 under HiCache 200 0.9765; s5x interval 10 0.9773 / 0.9765; s5f interval 10 0.9780 / 0.9773) | They cover only excluded comparisons; the admitted comparison has its own exact-command gate. |
| Q063 | The source analysis's derivation of interval 6 (a cycle of about 512 ms, 280 ms prefill passes, 42 ms decode iterations) and the per-pass fixed-overhead estimate (10-35 ms) | From earlier excluded runs and an analysis of an external leaderboard reference recipe; the public record gives only the inferred rule without numbers. |
| Q064 | Notes that interval 12 and interval 8 were queued but never run on the final stack | No measurement. |
| Q065 | The sealed record's private tree edges (the parent overview record, depends-on / enables / related links to other private nodes) and the experiment-ledger locators of the excluded arms | The public projection has the model collection as its parent and no edges; the excluded arms are not cited. |

## qwen38-host-only-mamba-ckpt

Public Handoff: [qwen38-host-only-mamba-ckpt](../../handoffs/qwen-3-8-flash-next/qwen38-host-only-mamba-ckpt/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q066 | Comparison `gate4-vs-s2-ref`: the AgentX score of the host-only bundle against the same-node device-checkpoint reference | A single directional pair run one after the other on different GPUs, with a bundled lever (device pool 960 to 480, host share 94 to 110 GB, slot-state kernel, LRU refresh); not a valid independent gain. |
| Q067 | Comparison `hostonly-vs-s3-same-day`: the AgentX score against a smaller device pool without host-only on the same day | Single runs on different GPUs; the host Mamba share, host KV and copy path also differ, so the control is incomplete. |
| Q068 | Comparison `hostonly-vs-s3-same-gpu`: the AgentX score against the smaller device pool on the same GPU about 12 hours apart | Single runs on different days with the same bundled lever; directional only. |
| Q069 | Comparison `hostonly-on-kernel-head`: the AgentX score after porting host-only to the fork kernel head | Concurrent single runs on different GPUs, the pool size changed too, and the candidate tree has no real-acceptance gate. |
| Q070 | Comparison `hostonly-on-s5`: the AgentX score with the host-only setting on the kernel stack with KernelForge ports | Concurrent single runs on different GPUs, and the pool size changed too; directional only. |
| Q071 | Derived score breakdowns of the pairs above (QPS, completed-request ISL, decode generation throughput deltas) | Derived from the same single directional pairs; they would restate the excluded throughput comparisons. |
| Q072 | Rate readouts of the readout runs (prefix tokens served per second from device and host, Mamba host loads, load-back durations, eviction times) | From the same single cross-GPU pairs; outside the admitted capacity and copy-correctness scope. |
| Q073 | Boot capacity against the pool-768 alternative (S3) and the pool-640 smoke boot | Not part of the admitted capacity comparison; S3 is only a partial control (different host share and copy path). |
| Q074 | The candidate run's headline AgentX score and the later best-stack score mentioned in the record | This record admits no throughput claim. |
| Q075 | The statement that an external leaderboard recipe also keeps checkpoints only on the host | External leaderboard comparison; not published. |
| Q076 | Infrastructure events after the stall in the native blocking mode (node fault, degradation and restart) | Shared-node events with no established causal link to the stall; only the stall itself is kept as a pitfall. |
| Q077 | The host-memory budget follow-up study (host Mamba share under the per-GPU host budget, with score deltas) | Belongs to the observation-only host-pool record and carries unqualified score deltas; only a qualitative capacity-planning pitfall is kept. |
| Q078 | The copy-overlap follow-up experiment (overlapping checkpoint copies with compute) | Correct but slightly negative in a clean pair, and closed; the nonpositive result stays in the private record. The run pair is published separately as a readout example in qwen38-ab-readout-protocol (`evict-origin-pair`), with a readout verdict only and no lever conclusion. |
| Q079 | The planned decomposition arms (the slot-state kernel alone, host-only at pool 768 or 384, host share 77 GB) | Never run; mentioned only in Limitations as the missing decomposition. |
| Q080 | The archived patch files hostonly_final_vs_fix1hc.patch and hostonly_vs_fix1hc.gate4.diff | They contain local knob names; the public code is fork PR #74, and these files are cited only as source-only rows. |
| Q081 | Undesensitized run metadata (knob lines, run summaries, the standalone repro summary.json with local paths) | They contain local paths, host names and local knob names; published only as desensitized excerpts or source rows. |
| Q082 | The sealed record's tree position, edges, ledger finding identifiers and approval notes | Private record structure and internal records. |

## qwen38-fp8-qsa-indexer

Public Handoff: [qwen38-fp8-qsa-indexer](../../handoffs/qwen-3-8-flash-next/qwen38-fp8-qsa-indexer/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q083 | Comparison `fp8-indexer-same-gpu`: the FP8 indexer AgentX score run afterwards on the control's GPU and paired after the fact | One run per arm, inside the same-configuration FAST spread, with different node neighbors, and recorded as within noise at the time; not a valid gain. |
| Q084 | Comparison `fp8-indexer-concurrent`: the FP8 indexer AgentX score from concurrent runs on different GPUs | A single run per arm, inside the FAST noise band; directional only. |
| Q085 | Derived score breakdowns of the pairs above (QPS, completed-request ISL, decode generation throughput deltas) | Derived from the same excluded pairs. |
| Q086 | The score gain predicted from the KV-to-score slope | A prediction from the slopes of other levers, not a measured gain. |
| Q087 | The serving-stack device-KV pair taken from the run-ledger records of the FAST arms | From ledger records of the excluded FAST arms; the boot pair carries the admitted capacity, and the boot log of the candidate-stack gate shows the FP8 pool. |
| Q088 | The candidate run's headline AgentX score and the later best-stack score mentioned in the record | This record admits no throughput claim. |
| Q089 | The statement that an external leaderboard software stack enables the FP8 indexer cache by default, and its boot-log line | External leaderboard comparison; not published. |
| Q090 | The precision reading of the FP8 draft index cache (a precision review item) | Inconclusive in the source; the public text keeps only a neutral pitfall about draft-layer precision. |
| Q091 | Other levers, the option ranking and the KV-to-score slope analysis of the KV-space study | Other levers, external leaderboard references and throughput inferences outside this record. |
| Q092 | The archived patch e_qsa_indexer_fp8_hip.patch | Uses a local enable-variable name; the public code is fork PR #75, and the patch is cited only as a source-only row. |
| Q093 | FAST run summaries, server commands and node-neighbor summaries of the excluded comparisons; ledger snapshot rows; noise reference notes | Evidence of excluded throughput comparisons and internal ledger records. |
| Q094 | The sealed record's tree position, edges and approval notes | Private record structure and internal records. |

## qwen38-forge-kernels

Public Handoff: [qwen38-forge-kernels](../../handoffs/qwen-3-8-flash-next/qwen38-forge-kernels/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q095 | Comparison `gdn-commit-ladder` (+4.43 %, ladder L0 to L1, node-b GPU 1, c256) | The ladder trees have only operator-level correctness and no covering real-acceptance gate; one run per arm. |
| Q096 | Comparison `qsa-decode-ladder` (+5.00 %, ladder L1 to L2) | Operator-level correctness only; the L2 tree also carries two default-off patches tested only on CPU; one run per arm. |
| Q097 | Comparison `ports-on-colleague-head` (+7.26 %, r4 against r5, c256) | Three ports bundled, one run per arm; the configuration of the s5 correctness smoke test (HiCache 200 with host-only on) differs from the scored runs, so there is no covering gate. |
| Q098 | Comparison `decode-ports-on-pr76-head` (+4.87 %, r25n against r30n) | Two ports bundled, one run per arm, and the port tree itself has no gate; the exact PR code is admitted only as a score-neutral reproduction check in `qwen38-fork-stack-adoption`. |
| Q099 | Comparison `qsa-prefill-it1-on-s5f` (+1.22 %) | Gated only through a superset stack (s5x) and superseded on the next fork head; one candidate run. |
| Q100 | Comparison `gdn-prefill-v2-on-s5f` (+0.78 %) | Cross-GPU (candidate on gpu0, reference on gpu1), one candidate run, below the FAST variability band. |
| Q101 | Comparison `hc-window-16k-on-s5f` (-0.13 %) | Neutral and cross-GPU. |
| Q102 | Comparison `prefill-kernels-on-pr70-head` (-2.03 %, r18 against r20) | Adverse and cross-GPU; whether the gate took effect was not checked. |
| Q103 | Comparison `qsa-scorer-hc-grid-c352` (+0.18 %) | Inside the FAST variability band of about 1 %, with two kernels bundled; the plain and eviction-free decode rates disagree. The run pair is published separately as a readout example in qwen38-ab-readout-protocol (`evfree-overshoot`), with a readout verdict only and no lever conclusion. |
| Q104 | Comparison `hc-extend-r6s-c352` (+0.34 %) | Two variables (kernel and admission log), with falling qps and plain decode rate; inconclusive. |
| Q105 | Comparison `fork-round3-supersedes` (+9.18 %) | It measures the fork owner's code, not a Forge kernel; admitted in `qwen38-fork-stack-adoption`. |
| Q106 | File items/code/port_main38_gdn_replayssm_compact_commit.patch | Ported onto a different fork head than the admitted comparison; the reviewed form is public as fork PR #78. |
| Q107 | The per-GPU cost gap in the proposal rationale (a gap-analysis signal against an external leaderboard result) | External leaderboard comparison; not published. |
| Q108 | The experiment tally (9 campaigns, 8 kernels: 4 measured slower, 2 derived slower, 2 faster) and the retrospective by person and timeline (branch visibility time, merge times, supervision lag) | Rests on excluded comparisons and on people and timelines; only the method lessons are published. |
| Q109 | Round-2 and round-3 kernel head-to-heads (QSA paged prefill, GDN chunk prefill, HC round 2, QSA indexer scorer, HC EXTEND r6s) and their in-process figures | Belong to excluded neutral, adverse or inconclusive comparisons. |
| Q110 | The derived split by operator family of the 11-12 % in-model decode gap between s7mgx4b and s8n | Derived values, not measured. |
| Q111 | The next discriminating experiment: a ladder that swaps one operator family at a time on s8n | Concerns the private stacks of excluded comparisons; replaced by a generic next-step suggestion. |

## qwen38-fork-stack-adoption

Public Handoff: [qwen38-fork-stack-adoption](../../handoffs/qwen-3-8-flash-next/qwen38-fork-stack-adoption/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q112 | Comparison `fork-pr70-head-vs-s5f` (+9.59 %, r14 against r18) | One run per arm, and the stack switch also dropped four experiment patches. |
| Q113 | Comparison `pr-tree-reproduces-s6` (+1.06 %, r18 against r21) | The tree used for the reproduction check has no real-acceptance gate of its own (its switch names differ from the gated s6). |
| Q114 | Comparison `own-decode-kernels-on-pr70-head` (+3.58 %) | Published only once, see `qwen38-forge-kernels` (`decode-kernels-on-pr70-head`). |
| Q115 | Comparison `fork-pr76-head-vs-pr70-head` (+7.42 %) | Cross-GPU (gpu1 against gpu0); fork PR #76 and aiter fork PR #27 arrived together. |
| Q116 | Comparison `own-decode-ports-on-pr76-head` (+4.87 %) | One run per arm, two ports bundled, and the port tree itself has no gate. |
| Q117 | Comparison `merged-head-equals-pr-heads` (-1.00 %) | Score-neutral by decode token rate; the merged head itself has no gate. |
| Q118 | Comparisons `gemm-rows-on-s7k` (-0.14 %) and `gemm-rows-on-s7m` (+1.90 %) | Score-neutral GEMM-row pairs without a gate of their own; only the method lesson is kept (read the decode token rate and the pass time next to the score). |
| Q119 | Comparison `node-move-and-pdi10` (+2.03 %) | Cross-node with a second variable (PDI 8 to 10); the node offset is not attributed. |
| Q120 | Comparison `own-levers-s7mgx2` (+1.83 %) | Eviction-confounded: KFD evictions took 2.56 % against 0.17 % of the benchmark wall time, beyond the 1-point rule. |
| Q121 | Comparisons `forge-scorer-grid-s7mgx3` (+0.18 %) and `forge-r6s-s7mgx4b` (+0.34 %) | Below the FAST variability band of about 1 %; the latter changed two variables. The +0.18 % run pair is published separately as a readout example in qwen38-ab-readout-protocol (`evfree-overshoot`), with a readout verdict only and no lever conclusion. |
| Q122 | The adoption-path table from s5f (612,525) to s8ng, with per-step attribution and the real-acceptance gates of the intermediate stacks | A historical chain across GPUs, nodes, PDI settings and concurrencies; the values are not additive and most steps are excluded. |
| Q123 | The derived split by operator family of the 11-12 % in-model decode gap (46-48 % in families without a Forge campaign) | Derived values, not measured. |
| Q124 | GEMM-row details: LM head 871.9 down to 352.6 us at M 544, in-model -0.775 / -0.769 ms, the rows still active after fork PR #79 (21 of 33; the GDN in_proj rows are never looked up; the out_proj rows lose at dispatch) | Belong to the excluded score-neutral GEMM-row comparisons; only the merge-semantics pitfall is published. |
| Q125 | Files items/code/gemm_rows/ (two CSV files and SHA256SUMS) | Not needed to replay the admitted claims: the rows are public in fork PR #80 (fork head fd490bb5), whose merged tables match the measured tables in a CPU replay. |
| Q126 | The later scheduler-option pair (2.0 % above this pair's mean) | Belongs to `qwen38-spf-rank-reuse`. |
| Q127 | The c416 run on s8ng (897,810) | Eviction-confounded (1.933 % against 0.009 % of the scored window; 2.44 % with warmup evictions counted); a boundary note only in this Handoff; the score is published separately as the readout example `evict-c416-vs-c384` of qwen38-ab-readout-protocol, with a readout verdict only and no lever conclusion. |
| Q128 | External leaderboard comparisons in the archive README (percentages of external results) | External leaderboard comparison; not published. |
| Q129 | The pitfall of rebuilding the private lever trees from manifests (patch apply order, corrected patch headers) | Concerns the excluded private lever trees; not needed by the admitted replay. |

## qwen38-spf-rank-reuse

Public Handoff: [qwen38-spf-rank-reuse](../../handoffs/qwen-3-8-flash-next/qwen38-spf-rank-reuse/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q130 | Comparison `optab-vs-917k-pair` (+1.99 % against the previous best pair) | Directional: the control delivered the same fork code as an overlay about 20 hours earlier, so two things changed at once. |
| Q131 | Comparison `optab-vs-same-day-s8ng` (+1.96 %, decode token rate +2.24 % / +2.35 %) | Directional: the control and the candidate differ in how the code was delivered. |
| Q132 | Comparison `optab-vs-devtimer-base` (+0.81 %) | Historical class: the control ran in a different regime, with the device timer on. |
| Q133 | Comparisons `opta-alone-first` (+2.39 %) and `opta-alone-replicate` (+0.52 %): the in-place prompt match alone | Not reproduced end to end (the replicate was flat) and without a real-acceptance gate. These runs are published separately as readout examples in qwen38-ab-readout-protocol (`aa-c384-evening`; for the control runs see `two-signal-disagree`), with a readout verdict only and no lever conclusion. |
| Q134 | The device-timer arm scores `devtimer-opta-score` (-0.87 %) and `devtimer-optab-score` (+0.51 %), and the device-timer column of the in-place match alone (r64e) | The scores are inside the FAST noise; r64e is the ungated option alone, and its exposed-time interval includes 0. |
| Q135 | The c256 comparisons after moving to a smaller host pool (HiCache 140 GB): with a 34 GB Mamba share (+1.52 %, single run) and with a 70 GB Mamba share (+0.36 %, neutral) | No real-acceptance gate at that pool size; one is a single run and the other a neutral result. |
| Q136 | The in-place prompt match analysis in production runs (r65 / r65b slope per waiting request and scheduler time per prefill pass) | Belongs to the excluded option-alone comparisons. |
| Q137 | The profiler trace with Python stacks (r48p8: 238.58 ms of prepare-path idle and 179.43 ms of CPU in get_next_batch_to_run out of 1,711.7 ms) | Stack collection inflates CPU time; superseded by the trace without stacks (only a qualitative caveat is published). |
| Q138 | The partial device-timer window of an unscored run on the overlay stack (r64, 835.2 s, stopped on a user instruction) | An unscored partial window; superseded by the matched three-arm A/B. |
| Q139 | The control-pair comparison r61c against r57ctl (score -0.45 %, decode token rate +0.53 %) | Only delivery-form context for the excluded directional comparisons. The run pair is published separately as a readout example in qwen38-ab-readout-protocol (`two-signal-disagree`), with a readout verdict only and no lever conclusion. |
| Q140 | The indirect reuse-rate estimate (reuse skips at least about 41 % of the per-request matches per pass, CI 30-51 %) | An indirect estimate from a ledger finding; the change has no reuse counter. |
| Q141 | The sealed record's private files items/code/pr83_spf_rank_reuse.diff and items/code/devtimer_arms.py | Outside the native layout assigned to the public projection; the PR is public and cited by number and head; the device-timer tool's inputs (server metric exports) were not archived, so it cannot be replayed with the public kit. |
| Q142 | The colleague's recipe file for the final configuration and PR provenance details (pushing account, review workflow identifiers) | Local setup and internal identifiers; the public record gives the PR head, the flags and a desensitized server command instead. |
| Q143 | Node software versions (host ROCm and amdgpu driver versions) and the CPU model of the benchmark host | Device and host details beyond the hardware facts allowed for publication. |
| Q144 | The sealed record's private tree edges and the ledger locators of the excluded arms | The public projection has the model collection as its parent and no edges; the excluded arms are not cited. |

## qwen38-ab-readout-protocol

Public Handoff: [qwen38-ab-readout-protocol](../../handoffs/qwen-3-8-flash-next/qwen38-ab-readout-protocol/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q145 | The single-run comparison of scheduler option (a) against its base | An ungated single-run optimization claim that its replicate did not reproduce; a lever delta outside this method record (it appears only as a one-line boundary note). |
| Q146 | The single-run GEMM-row overlay pair that prompted the decode-token-rate signal | A single-run lever delta; its adoption rationale is in the fork-stack record (it appears only as a one-line boundary note). |
| Q147 | The rejection of a prefill-decode interval change | That lever verdict reads the decode rate across a PDI change, which the readout rules this record publishes do not admit. Its pair was outside the 1-point rule only under the campaign's warmup-inclusive share (1.08 points; 0.003 on the scored interval). |
| Q148 | The device-timer mechanism A/B of the scheduler ranking options (exposed scheduler time, forward occupancy) | Carries a lever conclusion; it belongs to the scheduler ranking record as diagnostic context. |
| Q149 | Scores with the device timer on used as a same-configuration spread estimate | The timer overhead was not measured; context only. |
| Q150 | Noise-band estimates from runs outside the admitted comparisons (an admission-128 cross-GPU pair, a same-GPU c288 run cluster with a cross-GPU offset, a morning same-GPU pair on an earlier stack, the decode-rate spread assumed in a scheduler design note) | These runs are not among this record's admitted comparisons. |
| Q151 | Lever deltas quoted in the sealed record (the option (a) pair mean against its base, the first option (a)+(b) run against its base, the clean-recipe and checkpoint-copy-overlap reruns, and the cold-start recipe run against stack C, -0.87 %, which the campaign withheld under its warmup-inclusive eviction share, 1.14 points apart, although the arms were 0.86 points apart on the scored interval) | Lever conclusions or comparisons outside the admitted set; the checkpoint-copy-overlap rerun and the cold-start pair appear only as one-line boundary notes, without results. |
| Q152 | Two runs on a third node used only by the excluded GEMM-row pair | Not part of any admitted comparison. |
| Q153 | The sealed record's private tree position (the parent overview record and edges to other private records) | The internal experiment tree; the public record has qwen-3-8-flash-next as its parent and no edges. |
| Q154 | Local environment switch names, local commit ids, internal agent and tool names, host details and experiment run ids | Desensitization; replaced by descriptions, public fork PR numbers, node aliases and neutral run labels. |
| Q155 | The archive's pair readout files, pass-bucket analysis tools and the KFD sampler script | Cited only as SOURCE.json source rows; the readout values used are transcribed. |

## qwen38-baseline-sweep

Public Handoff: [qwen38-baseline-sweep](../../handoffs/qwen-3-8-flash-next/qwen38-baseline-sweep/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q156 | The concurrency-sweep score table at admission 128 (c64 to c256) and its designation as the experiment baseline | Early FAST scores of a stack that no real-acceptance gate covers; only the diagnostic procedure is admitted. |
| Q157 | Comparison c64 to c96 | An ungated curve point; different GPUs with windows run at the same time. |
| Q158 | Comparison c96 to c128 | An ungated curve point. |
| Q159 | Comparison c128 to c160 | Adverse and unexplained; different GPUs, and the c160 run started minutes after a fault on its GPU. |
| Q160 | Comparison c128 to c192 (plateau) | Neutral; different GPUs and overlapping windows. |
| Q161 | Comparison c192 to c256 (oversubscription) | Adverse; different GPUs; ungated. |
| Q162 | The score of the unchanged c192 replicate | A neutral score comparison; only its steady occupancy is used to show that the readout reproduces. |
| Q163 | The score and steady input-rate change of the admission-160 move test | Ungated single runs near the KV edge, inside an unmeasured noise band; only the queue, TTFT and decode-side readings are used. |
| Q164 | The steady input rate of the admission-192 partial run | The run faulted on the GPU and is invalid. |
| Q165 | Bring-up results (cold-start time, weight and KV-pool sizes, chat checks under real acceptance) | Outside the admitted diagnostic procedure; the bring-up smoke test is not a quality gate. |
| Q166 | The ten-question GSM8K chat matrix and the few-shot raw-prompt result | Not a qualified real-acceptance gate; the cause of the few-shot result was not established. |
| Q167 | Prefix-hit, uncached-token and ramp-against-steady input-rate trends across concurrency (the sweep's cache-hit and steady-input readings), and the c128-to-c192 completion-rate change in the research notes | They support only the excluded score comparisons; the research excerpts start after the completion-rate line. The c128-to-c192 host-hit, load-back, uncached-token, prefix-hit and loop-rate changes remain only as status cells of the hypothesis-matrix excerpt, as diagnostic evidence for the competing hypotheses rather than as results. |
| Q168 | Bring-up and harness traps (a broken client dependency, network-filesystem read errors, namespace-package and JIT-lock hazards, an orphan server) | Operations notes outside the admitted procedure; the pinned client dependency version is kept as an environment fact. |
| Q169 | The request error-count reconciliation of the sweep runs | A validity note for the excluded score rows. |
| Q170 | Comparison of the c192 score with a published external leaderboard result | External leaderboard comparison; not admitted in the public Wiki. |
| Q171 | Host hardware, operating system, kernel and driver versions of the node | Host and device details beyond the hardware facts allowed for publication. |

## qwen38-concurrency-c384

Public Handoff: [qwen38-concurrency-c384](../../handoffs/qwen-3-8-flash-next/qwen38-concurrency-c384/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q172 | Comparison `fix1-c224-admission-224` (score -12.50 %) | An adverse change (raising admission with the lanes); the admission-224 point was not gated. It appears only as the regime-1 binding-stage diagnosis, without scores. |
| Q173 | Comparisons `s2-lanes-c192-to-c224` (+7.89 %), `s2-c224-to-c256` (+7.07 %), `s2-c256-to-c288-same-gpu` (+4.31 %) | The S2 stack was never gated on the exact command; two of the steps are single runs; a change in request composition moved part of the score. |
| Q174 | Comparison `s3-c288-to-c320` (-1.68 %) | Adverse; S3 was never gated; the run directories were not archived. |
| Q175 | Comparisons `s5f-c256-to-c288` (+4.44 %) and `s5f-c288-to-c320` (-0.43 %) | The gate ran with HiCache 200, not the measured 450; the c256 pair spans two GPUs; the c320 step is neutral to adverse. |
| Q176 | Comparison `s5f-admission-224-c288` (-2.43 %) | Adverse and directional only (two GPUs run at the same time). |
| Q177 | Comparisons `s7mg-c288-to-c304` / `c320` / `c336` (+0.03 / +1.54 / +2.53 %) | The s7mg tree was not gated; single runs; the batch-size reading is second-hand and its readout file was not archived. |
| Q178 | Comparisons `s7mgx2-c288-to-c320` / `c336` / `c352` (+1.60 / +2.32 / +4.80 %) | The c288 anchor lost 2.556 % of the benchmark wall time to KFD queue evictions of the scheduler process (cause not established) against 0.317 % at c352 (no verdict under the 1-point rule); the eviction shares of c320 / c336 were not recorded. |
| Q179 | Comparisons `s7mgx4b-c352-to-c368` (+0.37 %) and the headline `s7mgx4b-c352-to-c384` (+0.45 %) | Inside the FAST noise band; single runs. Their running / queued means are published only as the regime-3 diagnosis. |
| Q180 | Comparison `admission-log-off-c384` (+0.02 %) | An instrumentation-overhead check, neutral; not an optimization. |
| Q181 | Comparison `s8ng-c384-to-c416` (-2.08 %) | Confounded by KFD queue evictions (1.933 % against 0.009 % of the scored window; 2.441 % with warmup evictions counted; cause not established); never replicated. The run pair is published separately as a readout example in qwen38-ab-readout-protocol (`evict-c416-vs-c384`), with a readout verdict only and no lever conclusion. |
| Q182 | Claims: c384 / admission 192 / PDI 10 as the operating point of s7mgx4b, s8ng and the final stack; the knee moving from c192 to c288 and then to c352-c384; lanes above admission still paying off up to c288 | Rest on excluded comparisons. |
| Q183 | References in the proposal rationale to external reference recipes (concurrency and admission settings of published external leaderboard runs) | External leaderboard comparison; not admitted in the public Wiki. |
| Q184 | Watch out 7 (the dependence on HiCache 450; throughput figures of the 140 GB host pool) | Belongs to the excluded host-pool comparisons. The two runs of the c256 pair are published separately as a readout example in qwen38-ab-readout-protocol (`aa-c256-host-budget`), with a readout verdict only and no lever conclusion. |
| Q185 | The node offsets of Watch out 5 (+3.9 % at the same configuration; about 7 % per iteration on s7mg) | Unattributed node-to-node offsets with no diagnostic value for the admitted procedure. The node offset is published separately as a one-line pitfall in Watch out 1 of qwen38-fork-stack-adoption. |
| Q186 | The latency notes of Watch out 8 (mean TTFT 7.8 s at S2 c288; 129 queued against 118 running in the final c384 run) | Tied to excluded operating points. |
| Q187 | The KFD eviction shares of the s7mg, s7mgx2 and s7mgx4b regime runs and the 1-point eviction rule | Belong to the A/B readout procedure record; used here only as reasons for exclusion. |
| Q188 | The scores, qps and completed-request ISL of all 35 runs (each run's summary.json) and the throughput columns of the steady-window timelines | The score comparisons are excluded; only the diagnostic columns are transcribed. |
| Q189 | The qps / ISL decompositions in the ledger and the s7mg batch-size finding | Decompositions of excluded comparisons. |
| Q190 | The real-acceptance gate files of s8n / s8ng | They cover only the excluded s8ng points; the gate path carries a colleague's prefix. |
| Q191 | The sealed record's native replay kit (items/result/summary.json, items/code/check.py, summary.schema.json, items/command) | This record is a historical projection of a diagnostic procedure, not a native comparison record. |

## qwen38-host-pool-memory-budget

Public Handoff: [qwen38-host-pool-memory-budget](../../handoffs/qwen-3-8-flash-next/qwen38-host-pool-memory-budget/README.md).

| ID | What | Why excluded |
| --- | --- | --- |
| Q192 | Comparisons `hc450-to-hc170-c384` (-29.71 %) and `hc450-to-hc140-c384` (-35.25 %) | Adverse throughput effects of the capacity reductions; ungated at 170 / 140 GB. |
| Q193 | Comparisons of the 140 GB concurrency sweep (c192 / c224 / c288 / c320 / c384 against the c256 pair, -11.19 to -5.81 %) | Ungated operating points at 140 / 34; no optimization claim. |
| Q194 | Comparisons `split-m34-to-m70-c256` (+12.75 %) and `split-m34-to-m70-c256-optab` (+11.46 %) | Ungated single candidate runs (no real-acceptance gate at 140 GB); published only as the gauge-level reading of the binding pool. |
| Q195 | Comparisons `optab-at-m34-c256` (+1.52 %) and `optab-at-m70-c256` (+0.36 %) | Ungated single runs; neutral at 70 / 70. |
| Q196 | Comparison `m70-c256-to-c288-optab` (-5.87 %) | Confounded by KFD queue evictions (7.657 % against 0.004 % of the scored window; 7.899 % with warmup evictions counted; cause not established); never replicated. The run pair is published separately as a readout example in qwen38-ab-readout-protocol (`evict-c288-vs-c256`), with a readout verdict only and no lever conclusion. |
| Q197 | Comparison `m110-to-m150-at-hc450` (-3.87 %) | An adverse throughput effect; published only as the gauge-level reading of the KV bottleneck. |
| Q198 | The host-memory discussion of the 450 / 170 / 140 GB settings | Outside this record's diagnostic scope; the budget is described as a per-GPU host-memory budget, and the neutral budget arithmetic is published. |
| Q199 | Claims: the best throughput at the 140 GB capacity (715,235.88, single run; 76.5 % of the best 450 GB pair), the best concurrency moving to c256, the recommended split Mamba 70 / KV 70 | Rest on excluded, ungated throughput comparisons. The 715,235.88 run is published separately as a readout example in qwen38-ab-readout-protocol (`evict-c288-vs-c256`), with a readout verdict only and no lever conclusion. |
| Q200 | Throughput-side signals of the split change (qps 7.270 / 7.234 -> 8.102, decode batch 65.5 / 65.4 -> 73.0, queued 84.0 / 83.7 -> 60.9, decode token rate deltas) | Signals of an excluded throughput comparison; the admitted reading uses only pool gauges and host-hit counters. |
| Q201 | The run summary JSON files and pair readouts (scores) of all runs | Throughput comparisons are excluded; only memory summaries, /metrics counters, server commands and environments are cited. |
| Q202 | The content of the host-memory research report beyond the budget arithmetic and the capacity inputs | Outside this record's scope; only the lines with the budget arithmetic and the capacity inputs are cited. |
| Q203 | The task request, the host-tier findings and the decision to set this direction aside, in the ledger | Internal session and decision records; the observations cite the archived originals instead. |
| Q204 | The name of this Handoff's private sealed-record directory | Not published: the three record files are pinned in SOURCE.json and the source ledger under the public alias path `maintainer/draft/handoffs/qwen38-host-pool-memory-budget/` by their digests, and the archived originals are cited directly; the public Handoff ID is the public alias of that private record. |
| Q205 | Queued points: a c288 replicate at 140 / 70 and a device-capacity point | Never run. |
| Q206 | The sealed record's native replay kit (items/result/summary.json, items/code/check.py, summary.schema.json, items/command) | This record is a historical projection of a capacity-planning procedure, not a native comparison record. |

## Private records not projected

The following private records are not projected into the public Wiki at all.

| ID | What | Why excluded |
| --- | --- | --- |
| Q207 | `pdx-case-qwen38-agentx-mi455x`: the experiment overview record (the overall trajectory from the c192 / admission 128 baseline to the final c384 pair, the binding-stage map and the final deployment) | Its only comparison (baseline to the final pair) is historical: node, concurrency, software stack and several levers differ at once, so it supports no quantitative claim. The measured pair of the final configuration and its gate are published by `qwen38-spf-rank-reuse`, and the corresponding Handoffs carry the claims of the individual levers. |
| Q208 | `pdx-qwen38-rejected-levers`: rejected and neutral serving levers (PDI 15, shortest-prefill-first alone, GPU_MAX_HW_QUEUES, checkpoint copy overlap, PDI 4, qkvwmma, HC decode rows, GEMM rows, the A4W4 MoE operator probe) and failed diagnostic runs | Each is adverse, neutral, inside the noise band or has only operator-level results (PDI 15 -3.09 %, SPF alone -3.01 %; A4W4 missed its target at the operator level), so there is no admissible comparison. The later effective remedies (scheduling, the adopted GEMM rows, checkpoint level 3) are handled by their own Handoffs. The checkpoint-copy-overlap run pair is published separately as a readout example in qwen38-ab-readout-protocol (`evict-origin-pair`), with a readout verdict only and no lever conclusion. |

## Knowledge PR 24 material held for a later review

The following material entered the private repository with Knowledge PR 24 but is outside the review scope of this increment and is held for a later review.

| ID | What | Why excluded |
| --- | --- | --- |
| Q209 | `tasks/agentx_ab_readout`: the A/B readout Task package that the PR adds (24 files at the reviewed revision) | This increment reviews only the sealed evidence records and the archive files they cite; the Task package is held for a later Task review. |
| Q210 | `tasks/pd_agentx_tuning`: the serving-tuning handbook update (9 files, including the Qwen evidence index and additions to levers and pitfalls) | This increment reviews only the sealed evidence records and the archive files they cite; the handbook update is held for a later review. |
