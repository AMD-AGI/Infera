# GLM-5.2 kernel cost roofline review

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:cpu` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:indexer` `main-kernel:moe` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `role:diagnostic` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 2026 SGLang GLM-5.2 MI355X decode profiles, TP4/DPA or TP8 and actual synthetic/production captures. Analysis workflow searches bottleneck with complete kernel visibility, per-step bins, hardware bytes estimate and actual phase coverage.

Original run identities: `production baseline TP4 profile`, `TP8 PP8 graph review`, `packet capture flag control`.

## Results

Historical profile audit found packet-capture mode hid verify-graph kernel events; turning DEBUG_CLR_GRAPH_PACKET_CAPTURE=0 revealed 1,937 kernels/step and all40/40 verify steps. True post-fix inter-step idle0.52–0.83 ms rather than earlier apparent34–47 ms profiler-start gap. Later real-shape review counts1,191–2,082 kernels/verify,711–925 under6us totaling3.2–4.3ms (10–17% verify); TP4 fitted batch intercept21.3ms close to measured-model 140GB/6.5TB/s=21.6ms. Distinguish low-load memory bandwidth and launch overhead from actual exposed high-load critical path.

Comparison: Verify profile completeness against graph steps and control packet-capture setting; remove profiler initialization artifact and separate actual graph span vs summed kernel time; fit step versus batch/context and compare intercept to measured bandwidth floor; distinguish source model estimates.

Validation: Retained kbybs actual timing outputs, original dispatch_floor and hardware bytes tables, analysis scripts including per-graph/phase classification; source documents specific controls and corrections. Raw complete traces were retained externally in source; project processed results and state exact limitations. No unrelated optimization performance assertion.

### Retained output and validation examples

- [004-summary_all_captures.txt](content/items/artifacts/004-summary_all_captures.txt)
- [011-kbybs_tp4_baseline.txt](content/items/artifacts/011-kbybs_tp4_baseline.txt)
- [012-kbybs_tp4_kopt_tp4.txt](content/items/artifacts/012-kbybs_tp4_kopt_tp4.txt)
- [016-RESULT.zh-CN.md](content/items/artifacts/016-RESULT.zh-CN.md)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [007-hw_model.py](content/items/artifacts/007-hw_model.py)
- [008-ctx_fit.py](content/items/artifacts/008-ctx_fit.py)
- [009-floor.py](content/items/artifacts/009-floor.py)
- [010-timeline.py](content/items/artifacts/010-timeline.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `c = json.load(open(os.environ["WIKI_PATH_001"]))` | [007-hw_model.py](content/items/artifacts/007-hw_model.py) (line 11) |
| `WIKI_PATH_002` | `127: trace decode-161450（本机 ${WIKI_PATH_002}）。flag 在镜像 libamdhip64.so.7.2.70200 里存在（strings），容器 env 已生效。` | [018-README.zh-CN.md](content/items/artifacts/018-README.zh-CN.md) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
- [008-ctx_fit.py](content/items/artifacts/008-ctx_fit.py)
- [009-floor.py](content/items/artifacts/009-floor.py)
- [010-timeline.py](content/items/artifacts/010-timeline.py)
- [011-kbybs_tp4_baseline.txt](content/items/artifacts/011-kbybs_tp4_baseline.txt)
- [012-kbybs_tp4_kopt_tp4.txt](content/items/artifacts/012-kbybs_tp4_kopt_tp4.txt)
- [013-WEEKLY-20261103-20261110.md](content/items/artifacts/013-WEEKLY-20261103-20261110.md)
- [014-KERNEL-PROGRESS-20261109.zh-CN.md](content/items/artifacts/014-KERNEL-PROGRESS-20261109.zh-CN.md)
- [015-REANALYSIS-20261112.zh-CN.md](content/items/artifacts/015-REANALYSIS-20261112.zh-CN.md)
- [016-RESULT.zh-CN.md](content/items/artifacts/016-RESULT.zh-CN.md)
- [017-BATCH-DIST.md](content/items/artifacts/017-BATCH-DIST.md)
- [018-README.zh-CN.md](content/items/artifacts/018-README.zh-CN.md)
