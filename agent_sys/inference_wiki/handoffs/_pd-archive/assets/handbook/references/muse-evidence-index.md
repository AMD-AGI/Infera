# Muse Spark AgentX evidence index

These records use `layout:aggregated` (`mix`) for the measured single-instance SGLang or vLLM stacks. The SGLang case also considers PP, DCP and PD feasibility, with the tested layout and GPU budgets qualified in the corresponding artifact. Timing, simulation and quality boundaries are per handoff. [Serving optimization workflow](../../../../../workflows/serving-optimization/README.md) · [PD worked case handoff](../../../../glm-5-2/glm52-case-study/README.md)

The post-checkpoint experiment artifacts use the `pdx-<id>` names from the draft handoff directory. Use the [public Muse casebook](../../../../by-model/muse-spark-open/README.md) to find retained artifacts and the source summary for held records.

## SGLang

| Handoff | Read for |
|---|---|
| [Aggregated campaign](../handoffs/case-muse-agentx-colocated/README.md) | Initial C40 checkpoint, later branches and the reproduced 1106 reference |
| TP8 capacity and topology (source evidence ID `pdx-muse-tp8-kv-topology`) (`pdx-muse-tp8-kv-topology`) | C96/C128 knee, A21 repeats, PP/DCP exploration |
| TP8 runtime recovery (source evidence ID `pdx-muse-tp8-sdma-baseline`) (`pdx-muse-tp8-sdma-baseline`) | SDMA=0 control, bimodal step latency and the restored reference |
| TP8 kernel composition (source evidence ID `pdx-muse-tp8-kernel-composition`) (`pdx-muse-tp8-kernel-composition`) | VERIFY, EXTEND, JRP, JIT and portability boundaries |
| [FOOWW and SWA reuse](../handoffs/muse-fooww-prefix-reuse/README.md) | Fixed-C pairs, match counting and recompute |
| [TP4 scratch crash](../handoffs/muse-tp4-scratch-crash/README.md) | Control repro and runtime stability setting |
| [Fixed-C decode anatomy](../handoffs/muse-tp4-decode-step-anatomy/README.md) | Live kernel and peer latency, actual concurrency |
| [EP4 placement](../handoffs/muse-ep4-expert-placement/README.md) | Timing and routing fit, C40/C56/C58 outcomes and online-port rejection |
| C58 operating point (source evidence ID `pdx-muse-tp4-c58-operating-point`) (`pdx-muse-tp4-c58-operating-point`) | FOOWW-dependent scaling, policy and C60 request mix |
| Prefill pipeline stabilization (source evidence ID `pdx-muse-tp4-prefill-pipeline`) (`pdx-muse-tp4-prefill-pipeline`) | Chunk cliff, pipeline switch and separate low-ISL outlier |
| [Public C58 sweep](../../../../muse-spark-open/pdx-muse-tp4-c58-public-sweep/README.md) (`pdx-muse-tp4-c58-public-sweep`) | No-permutation tested recipe, throughput and interactivity pair |
| [Calibrated profiler](#calibrated-profiler) | Live VERIFY window and graph capture follow-up |

## vLLM

| Handoff | Read for |
|---|---|
| Aggregated vLLM campaign (source evidence ID `pdx-case-muse-agentx-vllm`) (`pdx-case-muse-agentx-vllm`) | Bring-up, CPU KV, exact and approximate milestones |
| Exact prefill improvement (source evidence ID `pdx-muse-vllm-exact-prefill`) (`pdx-muse-vllm-exact-prefill`) | 8k cap, exthost and patch-level exactness |
| Replay-on-SWA-cut (source evidence ID `pdx-muse-vllm-swa-replay`) (`pdx-muse-vllm-swa-replay`) | Approximate replay AB/BA, exact hostonly follow-up, excess work |
| Host-tier stalls (source evidence ID `pdx-muse-vllm-host-tier-stalls`) (`pdx-muse-vllm-host-tier-stalls`) | Exposed idle, LRU compaction, GC and recompute storms |

## Branch connections

| Evidence from | Informed | What changed |
|---|---|---|
| TP8 layout and capacity experiments | FOOWW investigation | Large full-KV pools left a cache-reuse problem. PP and DCP introduced different pacing, communications and cache constraints |
| TP8 runtime recovery | Kernel and concurrency repeats | The SDMA control anchored later C112. Two-warmup numbers remain their own regime |
| Scratch workaround | Fixed-C FOOWW port | The control reproduced the TP4 fault. Repeat the cache pair on the stable runtime |
| FOOWW reuse | C58 operating point | Higher concurrency became viable and moved the binding phase toward prefill |
| C40 VERIFY profile | Expert placement | Peer wait motivated histogram fitting and site-specific A/B |
| C58 operating point | Prefill pipeline and public sweep | Diagnose the chunk cliff, then measure the configuration-only frontier point |
| SGLang prefix-boundary evidence | vLLM exact prefill, replay and host stalls | Reproduce the mechanism across engine-specific cache semantics and qualify the separate correctness regime |

## Source packups

Paths here refer to the original Infera Muse experiment worktree. Individual handoffs include pinned source locators and, for new version-1 records, SHA-256s of source files. The upload retains the qualified decision evidence, not every replicate log, trace or archived environment file.

| Snapshot | Main evidence routed into |
|---|---|
| `muse_agentx_20261027.packup_20261027` and `muse_agentx_opt_20261027.packup_20261030` | Initial reproduction, coarse KV trials and A21/A24 |
| `muse_agentx_opt_20261027.packup_20261103`, `20261104`, `20261104b` | Kernel ladder, VERIFY accounting and PP/DCP design |
| `muse_agentx_opt_20261027.packup_20261105`, `20261107` | PP/DCP, HiCache and SWA capacity alternatives |
| `muse_agentx_opt_20261027.packup_20261110` | Runtime recovery, FOOWW, JIT and C112 kernel composition |
| `muse_agentx_opt_20261027.packup_20261112` | 1106 reproduction, image-port comparisons, C40 FOOWW/EP4 |
| `muse_agentx_opt_20261027.packup_20261116`, `20261117`, `20261118` | Higher concurrency, late profile windows, site repeats, Ulysses pipeline |
| `muse_agentx_opt_20261027/calibprof_server_profile*.packup_20261113` | Calibrated profiler window and capture-mode evidence |
| `muse_upstream_pr_20261119/dl_run42879019953` and `dl_run45324251770` | Public C40 and C58 sweep artifact comparison |
| `muse_vllm_20261118/muse_vllm_mi355x.packup_20261119` | Native CPU offload, batch cap and exact exthost |
| `muse_vllm_20261118/deliverables_1123/muse_vllm_mi355x.packup_20261123` | Replay, host diagnostics, correctness and follow-up |

The two historical reports ledgered 119 and 87 decisions or investigations. They mix repeated tests, analysis, method changes and operational events. Their original sources are under `muse_agentx_opt_20261027/research/{progress_report,progress_report_p3}/data`. The selected handoffs above are organized by the questions that changed experiment direction.

### Calibrated profiler

Use the standalone draft task `calibprof_server_profile` and its `muse-calibprof-tp4-c40-v180p1` handoff for the 4-rank, 20-VERIFY-step window protocol. The capture follow-up (knowledge PR #9, merged into branch `work/yihou/calibprof-server-profile-20261113` at commit 961cb6e, not into `main`) describes capture-to-replay attribution. Use the original capture-mode tools and file hashes to investigate a captured graph. The high-C prefill investigation used provisional timing where the window included unattributed work.
