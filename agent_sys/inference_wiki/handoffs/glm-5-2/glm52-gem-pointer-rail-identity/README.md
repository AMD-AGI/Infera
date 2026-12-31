# GLM-5.2 SGLang GEM pointer device identity and RDMA rail selection

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Verify the allocator reports the GPU that owns each GEM pointer.

## Run and environment

November 16 SGLang GLM-5.2 MI355X, distinct KFD/GEM memory allocation path, Mooncake destination-local rail and corrected active provider. Same-GPU memory identity probe and production 4+4 / 8+8 integration. AgentX timing used simulated acceptance with separate native gates.

Original run identities: `gem-pointer-device 1116T1052`, `corrected P4D4 c104-1116T1202`, `corrected P8D8 C208`.

## Results

The same GEM buffer on actual GPU 5 was reported device=0 by old hipPointerGetAttributes interception, while corrected interception and ordinary KFD memory both reported device=5. Under destination-local rail mapping, corrected production P4D4 C104 score was 53,351 tok/s/GPU with 198/200 real probe, smoke 6/6, 16K 32/32 twice and true acceptance 3.66. Corrected P8D8 distributed traffic over eight NICs (15–22 TB each) with no transfer failures. About 150,000 ACK timeouts remained on the eight rails. Source documents invalid old runs concentrated on ionic_0; they establish mechanism, not a qualified old throughput baseline.

Comparison: Direct GPU 5 KFD versus GEM pointer attributes, then old vs fixed shim in same single-process test; inspect rail counters on corrected stack. Historical old P4D4 score 48,903 is invalid by source due wrong device path, do not claim isolated +9.1% serving improvement.

Validation: Actual gem-pointer-device.txt directly shows old/new device fields; source documents genuine production gates 198/200 and 195/200 and full 3600-second completed runs. Runtime counters/score summaries and exact patch survive. Scope verified device identity and routing recovery.

### Retained output and validation examples

- [001-gem-pointer-device.txt](content/items/artifacts/001-gem-pointer-device.txt)
- [004-ionic-counter-deltas.txt](content/items/artifacts/004-ionic-counter-deltas.txt)
- [005-score-p4d4-gemfix-c104.txt](content/items/artifacts/005-score-p4d4-gemfix-c104.txt)
- [006-score-p8d8-gemfix-c208.txt](content/items/artifacts/006-score-p8d8-gemfix-c208.txt)
- [007-hold-p4-p4.out](content/items/artifacts/007-hold-p4-p4.out)
- [008-hold-p8-p8.out](content/items/artifacts/008-hold-p8-p8.out)

## Reproduction

On GPU 5 compare ordinary KFD and GEM pointers before and after the interception change. Verify active rail selection on P4D4 and inspect the eight NIC byte totals on P8D8.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [002-hip_gem_alloc-device.diff](content/items/artifacts/002-hip_gem_alloc-device.diff)
- [003-hip_gem_alloc.c](content/items/artifacts/003-hip_gem_alloc.c)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `== run=${WIKI_PATH_001} window 2026-11-16 12:26:18 .. 2026-11-16 13:26:18` | [005-score-p4d4-gemfix-c104.txt](content/items/artifacts/005-score-p4d4-gemfix-c104.txt) (line 1) |
| `WIKI_PATH_002` | `== run=${WIKI_PATH_002} window 2026-11-16 11:34:27 .. 2026-11-16 12:34:27` | [006-score-p8d8-gemfix-c208.txt](content/items/artifacts/006-score-p8d8-gemfix-c208.txt) (line 1) |

## Limitations

An invalid device identity concentrated old traffic on one NIC. Those runs cannot serve as valid throughput controls.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-gem-pointer-device.txt](content/items/artifacts/001-gem-pointer-device.txt)
- [002-hip_gem_alloc-device.diff](content/items/artifacts/002-hip_gem_alloc-device.diff)
- [003-hip_gem_alloc.c](content/items/artifacts/003-hip_gem_alloc.c)
- [004-ionic-counter-deltas.txt](content/items/artifacts/004-ionic-counter-deltas.txt)
- [005-score-p4d4-gemfix-c104.txt](content/items/artifacts/005-score-p4d4-gemfix-c104.txt)
- [006-score-p8d8-gemfix-c208.txt](content/items/artifacts/006-score-p8d8-gemfix-c208.txt)
- [007-hold-p4-p4.out](content/items/artifacts/007-hold-p4-p4.out)
- [008-hold-p8-p8.out](content/items/artifacts/008-hold-p8-p8.out)
