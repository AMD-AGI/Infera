# DeepSeek-V4.1 Flash vLLM Engram HIP VMM placement and worker stalls

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:memory` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:all` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Correlate startup and long worker stalls with Engram memory placement.

## Run and environment

DeepSeek-V4.1 Flash vLLM on MI355X. The B0, C0 and C2 startup and burst tests used four workers and independent host event logs.

Original run identities: `hangB0 hang-r4-a4w4p-1124T1351`, `hangC0 hang2-r4-a4w4p-1124T1658`, `hangC2 hang2-r4-hipvmm-1124T1840`.

## Results

Moving Engram host tables into HIP VMM: startup 617 s vs 1,517/2,168, >5s stalls 0 vs 11/3; C2 worker evictions .01–1.7s despite 16.2M page migrations over 20 min. Four worker logs verified VMM host tables shared across DP replicas.

Comparison: Original repeated burst reproduction before and after VMM; different nodes/co-tenant jobs, identical issue-triggering workload, direct event alignment.

Validation: No numerical model changes, source R9 later gate passed .960/needles/kv-aware; stability probe C2 completed startup+4 cycles. Original actual source logs and summaries survive.

### Retained output and validation examples

- [007-summary.txt](content/items/artifacts/007-summary.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [017-summary.txt](content/items/artifacts/017-summary.txt)

### Executed event-alignment diagnostic


The original KFD/host migration comparison records 37/92/175 s stalls in the prior hangC0 arm and zero stalls above 5 s in the corresponding VMM arm. The [event-alignment record](content/items/diagnostic/event-alignment.json) gives the actual per-process eviction evidence and observation boundary. Distinguish engine-owned queue evictions from co-tenant and cache-server processes.

## Reproduction

Align burst boundaries in B0, C0 and C2 with worker eviction times. Verify the two shared host tables in each C2 worker log and recount stalls above five seconds.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-r4-a4w4p.sh](content/items/artifacts/001-r4-a4w4p.sh)
- [002-r4-hipvmm.sh](content/items/artifacts/002-r4-hipvmm.sh)
- [003-arm.sh](content/items/artifacts/003-arm.sh)
- [008-arm.sh](content/items/artifacts/008-arm.sh)
- [013-arm.sh](content/items/artifacts/013-arm.sh)
- [018-pipeline_hang2.sh](content/items/artifacts/018-pipeline_hang2.sh)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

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

Node and co-tenant pressure varied. Count affected worker time separately from elapsed time and retain the later R9 quality check as a separate run. hangC2 did not protect the UMBP host pool: the process that, by start order, was the UMBP server (418 GiB pool) was evicted once for 209 s (18:54:43–18:58:12). The prefill's UMBP client then marked UMBP unavailable and recomputed, so the prefill GPUs did not stall but the UMBP cache was lost for that time. The stall counts above cover the engine workers only. The later UMBP pool in HIP VMM host memory (hangE) brought the UMBP server's total eviction time to 0 s, with 11 sub-second evictions.

Step recorder: VPD_STEPLOG_DIR loaded instr/vpd_steplog.py. The pinned revision's version, which adds VPD_STEPLOG_FLUSH_S and VPD_STEPLOG_BEGIN, was committed on 2026-11-25, after these runs. The version committed before them is 301c5686ae6b5e6b0724aed2692e548690ba819c:contributor/vllm-1p1d-dsv41-cluster-a-20261123/instr/vpd_steplog.py:441f98863f2f050b7d91697d807e0a0893c7070e80aafc41407e99da6d30febf, loaded by 0462ce11e53aa923bf0ff7bae19e6c140f1f1f34:contributor/vllm-1p1d-dsv41-cluster-a-20261123/instr/vpd_steplog.pth:e061f0eb5f39dad0cd72d6d76809ecc637a5073afa9954a738326f2a8a517343.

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
