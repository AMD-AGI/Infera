# DeepSeek-V4.1 Flash engram vmm stall repro

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:memory` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

DSv4.1 Flash, vLLM, MI355X. Preserve the original workload, graph/MTP mode, stage and measurement boundary.

Original run identities: `hangB0 hang-r4-a4w4p-1124T1351`, `hangC0 hang2-r4-a4w4p-1124T1658`, `hangC2 hang2-r4-hipvmm-1124T1840`.

## Results

Moving Engram host tables into HIP VMM: startup 617 s vs1,517/2,168, >5s stalls 0 vs11/3; C2 worker evictions .01–1.7s despite 16.2M page migrations over 20 min. Four worker logs verified VMM host tables shared across DP replicas.

Comparison: Original repeated burst reproduction before and after VMM; different nodes/co-tenant jobs, identical issue-triggering workload, direct event alignment.

Validation: No numerical model changes, source R9 later gate passed .960/needles/kv-aware; stability probe C2 completed startup+4 cycles. Original actual source logs and summaries survive.

### Retained output and validation examples

- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [017-summary.txt](content/items/artifacts/017-summary.txt)

### Executed event-alignment diagnostic


The original KFD/host migration comparison records 37/92/175 s stalls in the prior hangC0 arm and zero stalls above 5 s in the corresponding VMM arm. The [event-alignment record](content/items/diagnostic/event-alignment.json) gives the actual per-process eviction evidence and observation boundary. Distinguish engine-owned queue evictions from co-tenant and cache-server processes.

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-r4-a4w4p.sh](content/items/artifacts/001-r4-a4w4p.sh)
- [002-r4-hipvmm.sh](content/items/artifacts/002-r4-hipvmm.sh)
- [003-arm.sh](content/items/artifacts/003-arm.sh)
- [008-arm.sh](content/items/artifacts/008-arm.sh)
- [013-arm.sh](content/items/artifacts/013-arm.sh)
- [018-pipeline_hang2.sh](content/items/artifacts/018-pipeline_hang2.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-r4-a4w4p.sh](content/items/artifacts/001-r4-a4w4p.sh) (line 5) |
| `WIKI_PATH_002` | `source ${WIKI_PATH_002}` | [002-r4-hipvmm.sh](content/items/artifacts/002-r4-hipvmm.sh) (line 7) |
| `WIKI_PATH_003` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_003}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_004})` | [003-arm.sh](content/items/artifacts/003-arm.sh) (line 10) |
| `WIKI_PATH_004` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_003}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_004})` | [003-arm.sh](content/items/artifacts/003-arm.sh) (line 10) |
| `WIKI_PATH_005` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_005}","torch_profiler_with_stack":false}')` | [003-arm.sh](content/items/artifacts/003-arm.sh) (line 11) |
| `WIKI_PATH_006` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_006}","torch_profiler_with_stack":false}')` | [003-arm.sh](content/items/artifacts/003-arm.sh) (line 12) |
| `WIKI_PATH_007` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_007}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_008})` | [008-arm.sh](content/items/artifacts/008-arm.sh) (line 10) |
| `WIKI_PATH_008` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_007}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_008})` | [008-arm.sh](content/items/artifacts/008-arm.sh) (line 10) |
| `WIKI_PATH_009` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_009}","torch_profiler_with_stack":false}')` | [008-arm.sh](content/items/artifacts/008-arm.sh) (line 11) |
| `WIKI_PATH_010` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_010}","torch_profiler_with_stack":false}')` | [008-arm.sh](content/items/artifacts/008-arm.sh) (line 12) |
| `WIKI_PATH_011` | `# arm ${WIKI_PATH_011}` | [013-arm.sh](content/items/artifacts/013-arm.sh) (line 1) |
| `WIKI_PATH_012` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_012}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_013})` | [013-arm.sh](content/items/artifacts/013-arm.sh) (line 13) |
| `WIKI_PATH_013` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_012}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_013})` | [013-arm.sh](content/items/artifacts/013-arm.sh) (line 13) |
| `WIKI_PATH_014` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_014}","torch_profiler_with_stack":false}')` | [013-arm.sh](content/items/artifacts/013-arm.sh) (line 14) |
| `WIKI_PATH_015` | `GS_X+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"${WIKI_PATH_015}","torch_profiler_with_stack":false}')` | [013-arm.sh](content/items/artifacts/013-arm.sh) (line 15) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-r4-a4w4p.sh](content/items/artifacts/001-r4-a4w4p.sh)
- [002-r4-hipvmm.sh](content/items/artifacts/002-r4-hipvmm.sh)
- [003-arm.sh](content/items/artifacts/003-arm.sh)
- [004-host-telemetry.txt](content/items/artifacts/004-host-telemetry.txt)
- [005-repro-1.txt](content/items/artifacts/005-repro-1.txt)
- [006-slow-steps.txt](content/items/artifacts/006-slow-steps.txt)
- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [008-arm.sh](content/items/artifacts/008-arm.sh)
- [009-host-telemetry.txt.gz](content/items/artifacts/009-host-telemetry.txt.gz)
- [010-repro-1.txt](content/items/artifacts/010-repro-1.txt)
- [011-slow-steps.txt](content/items/artifacts/011-slow-steps.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-arm.sh](content/items/artifacts/013-arm.sh)
- [014-host-telemetry.txt.gz](content/items/artifacts/014-host-telemetry.txt.gz)
- [015-repro-1.txt](content/items/artifacts/015-repro-1.txt)
- [016-slow-steps.txt](content/items/artifacts/016-slow-steps.txt)
- [017-summary.txt](content/items/artifacts/017-summary.txt)
- [018-pipeline_hang2.sh](content/items/artifacts/018-pipeline_hang2.sh)
- [Original KFD event-alignment output](content/items/diagnostic/event-alignment.json)
