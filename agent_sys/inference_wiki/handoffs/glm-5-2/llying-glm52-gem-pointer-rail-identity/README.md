# GLM-5.2 gem pointer rail identity

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 16 SGLang GLM-5.2 MI355X, distinct KFD/GEM memory allocation path, Mooncake destination-local rail and corrected active provider. Same-GPU memory identity probe and production 4+4 / 8+8 integration.

Original run identities: `gem-pointer-device 1116T1052`, `corrected P4D4 c104-1116T1202`, `corrected P8D8 C208`.

## Results

The same GEM buffer on actual GPU5 was reported device=0 by old hipPointerGetAttributes interception, while corrected interception and ordinary KFD memory both reported device=5. Under destination-local rail mapping, corrected production P4D4 C104 score was 53,351 tok/s/GPU with 198/200 real probe, smoke 6/6, 16K 32/32 twice and true acceptance 3.66. Corrected P8D8 distributed traffic over eight NICs (15–22 TB each) with no transfer failures. Source documents invalid old runs concentrated on ionic_0; they establish mechanism, not a qualified old throughput baseline.

Comparison: Direct GPU5 KFD versus GEM pointer attributes, then old vs fixed shim in same single-process test; inspect rail counters on corrected stack. Historical old P4D4 score 48,903 is invalid by source due wrong device path, do not claim isolated +9.1% serving improvement.

Validation: Actual gem-pointer-device.txt directly shows old/new device fields; source documents genuine production gates 198/200 and 195/200 and full 3600-second completed runs. Runtime counters/score summaries and exact patch survive. Scope verified device identity and routing recovery.

### Retained output and validation examples

- [001-gem-pointer-device.txt](content/items/artifacts/001-gem-pointer-device.txt)
- [004-ionic-counter-deltas.txt](content/items/artifacts/004-ionic-counter-deltas.txt)
- [005-score-p4d4-gemfix-c104.txt](content/items/artifacts/005-score-p4d4-gemfix-c104.txt)
- [006-score-p8d8-gemfix-c208.txt](content/items/artifacts/006-score-p8d8-gemfix-c208.txt)
- [007-hold-p4-291495.out](content/items/artifacts/007-hold-p4-291495.out)
- [008-hold-p8-291252.out](content/items/artifacts/008-hold-p8-291252.out)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [002-hip_gem_alloc-device.diff](content/items/artifacts/002-hip_gem_alloc-device.diff)
- [003-hip_gem_alloc.c](content/items/artifacts/003-hip_gem_alloc.c)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `== run=${WIKI_PATH_001} window 2026-11-16 12:26:18 .. 2026-11-16 13:26:18` | [005-score-p4d4-gemfix-c104.txt](content/items/artifacts/005-score-p4d4-gemfix-c104.txt) (line 1) |
| `WIKI_PATH_002` | `== run=${WIKI_PATH_002} window 2026-11-16 11:34:27 .. 2026-11-16 12:34:27` | [006-score-p8d8-gemfix-c208.txt](content/items/artifacts/006-score-p8d8-gemfix-c208.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-gem-pointer-device.txt](content/items/artifacts/001-gem-pointer-device.txt)
- [002-hip_gem_alloc-device.diff](content/items/artifacts/002-hip_gem_alloc-device.diff)
- [003-hip_gem_alloc.c](content/items/artifacts/003-hip_gem_alloc.c)
- [004-ionic-counter-deltas.txt](content/items/artifacts/004-ionic-counter-deltas.txt)
- [005-score-p4d4-gemfix-c104.txt](content/items/artifacts/005-score-p4d4-gemfix-c104.txt)
- [006-score-p8d8-gemfix-c208.txt](content/items/artifacts/006-score-p8d8-gemfix-c208.txt)
- [007-hold-p4-291495.out](content/items/artifacts/007-hold-p4-291495.out)
- [008-hold-p8-291252.out](content/items/artifacts/008-hold-p8-291252.out)
