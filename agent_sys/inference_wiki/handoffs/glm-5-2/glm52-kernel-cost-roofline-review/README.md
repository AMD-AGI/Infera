# GLM-5.2 SGLang decode kernel visibility and roofline cost review

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:cpu` `bottleneck:kernel` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:indexer` `main-kernel:moe` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Check kernel visibility before estimating launch and memory cost.

## Run and environment

November 2026 SGLang GLM-5.2 MI355X decode profiles, TP4/DPA or TP8 and actual synthetic/production captures. Analysis workflow searches bottleneck with complete kernel visibility, per-step bins, hardware bytes estimate and actual phase coverage.

Original run identities: `production baseline TP4 profile`, `TP8 PP8 graph review`, `packet capture flag control`.

## Results

Historical profile audit found packet-capture mode hid verify-graph kernel events; turning DEBUG_CLR_GRAPH_PACKET_CAPTURE=0 revealed 1,937 kernels/step and all 40/40 verify steps. True post-fix inter-step idle 0.52–0.83 ms rather than earlier apparent 34–47 ms profiler-start gap. Later real-shape review counts 1,191–2,082 kernels/verify,711–925 under 6us totaling 3.2–4.3ms (10–17% verify); TP4 fitted batch intercept 21.3ms close to measured-model 140GB/6.5TB/s=21.6ms. Distinguish low-load memory bandwidth and launch overhead from actual exposed high-load critical path.

Comparison: Verify profile completeness against graph steps and control packet-capture setting; remove profiler initialization artifact and separate actual graph span vs summed kernel time; fit step versus batch/context and compare intercept to measured bandwidth floor; distinguish source model estimates.

Validation: Retained kbybs actual timing outputs, original dispatch_floor and hardware bytes tables, analysis scripts including per-graph/phase classification; source documents specific controls and corrections. Only processed timings are available here. The raw traces stayed in external storage. No unrelated optimization performance assertion.

### Retained output and validation examples

- [004-summary_all_captures.txt](content/items/artifacts/004-summary_all_captures.txt)
- [011-kbybs_tp4_baseline.txt](content/items/artifacts/011-kbybs_tp4_baseline.txt)
- [glm52-indexer-k3-dispatch-grouping/005-kbybs_tp4_kopt_tp4.txt](../glm52-indexer-k3-dispatch-grouping/content/items/artifacts/005-kbybs_tp4_kopt_tp4.txt)
- [016-RESULT.md](content/items/artifacts/016-RESULT.md)

## Reproduction

Compare verify coverage with packet capture on and off. Exclude profiler initialization, bin actual graph kernels by shape and compare the fitted step intercept against the recorded bytes model.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [007-hw_model.py](content/items/artifacts/007-hw_model.py)
- [glm52-decode-rank-step-fit/014-ctx_fit.py](../glm52-decode-rank-step-fit/content/items/artifacts/014-ctx_fit.py)
- [009-floor.py](content/items/artifacts/009-floor.py)
- [010-timeline.py](content/items/artifacts/010-timeline.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `c = json.load(open(os.environ["WIKI_PATH_001"]))` | [007-hw_model.py](content/items/artifacts/007-hw_model.py) (line 11) |

## Limitations

The first apparent idle gap came from capture startup. Summed short-kernel duration is not the exposed critical path.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-dispatch_floor.txt](content/items/artifacts/001-dispatch_floor.txt)
- [002-hw_bytes_tp4.txt](content/items/artifacts/002-hw_bytes_tp4.txt)
- [003-hw_bytes_tp8.txt](content/items/artifacts/003-hw_bytes_tp8.txt)
- [004-summary_all_captures.txt](content/items/artifacts/004-summary_all_captures.txt)
- [005-prod_real_tp4_c104_ms.txt](content/items/artifacts/005-prod_real_tp4_c104_ms.txt)
- [006-prod_real_2p1d_c208_tp8_ms.txt](content/items/artifacts/006-prod_real_2p1d_c208_tp8_ms.txt)
- [007-hw_model.py](content/items/artifacts/007-hw_model.py)
- [glm52-decode-rank-step-fit/014-ctx_fit.py](../glm52-decode-rank-step-fit/content/items/artifacts/014-ctx_fit.py)
- [009-floor.py](content/items/artifacts/009-floor.py)
- [010-timeline.py](content/items/artifacts/010-timeline.py)
- [011-kbybs_tp4_baseline.txt](content/items/artifacts/011-kbybs_tp4_baseline.txt)
- [glm52-indexer-k3-dispatch-grouping/005-kbybs_tp4_kopt_tp4.txt](../glm52-indexer-k3-dispatch-grouping/content/items/artifacts/005-kbybs_tp4_kopt_tp4.txt)
- [013-WEEKLY-20261103-20261110.md](content/items/artifacts/013-WEEKLY-20261103-20261110.md)
- [014-KERNEL-PROGRESS-20261109.md](content/items/artifacts/014-KERNEL-PROGRESS-20261109.md)
- [015-REANALYSIS-20261112.md](content/items/artifacts/015-REANALYSIS-20261112.md)
- [016-RESULT.md](content/items/artifacts/016-RESULT.md)
- [glm52-decode-rank-step-fit/013-BATCH-DIST.md](../glm52-decode-rank-step-fit/content/items/artifacts/013-BATCH-DIST.md)
- [018-README.md](content/items/artifacts/018-README.md)
