# DeepSeek-V4.1 Flash vLLM prefill host KV pool size, evictions and recompute

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:cache` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure how a larger prefill host pool changes eviction and recompute counts.

## Run and environment

Corrected k39 1P1D four MI355X, P/D immutable Engram cross-leg shared table, UMBP 800/1000 GB, same-node C1152. Larger 1100GB unshared pool had pressure/−12.7% throughput. The two pool-size comparison arms both use sharing and had passed gates. The AgentX timing used simulated acceptance 2.43.

Original run identities: `h02-a08b-xleg800-c1152`, `h01-a08-xleg1000-c1152`, `h03-a05 baseline`, `h04-a08 repeat`.

## Results

With shared Engram and same C1152, host UMBP pool 800 -> 1000 GB increased realized pool by 25%; object evictions 143k ->108k (~−24.5%), P computed tokens per request 8,566 ->8,429 (−1.6%); P full step 448 ->447 ms. KFD evictions zero in both. Throughput 820,621 vs 825,266 is not a causal gain (later baseline 829,392, repeat 831,215 near noise). This demonstrates a cache-capacity benefit and usable budget, independent from the already admitted Engram sharing mechanism.

Comparison: h01 vs h02 isolate pool size within the shared-table arm. h01 first, h02 second, h03 baseline then h04 repeat. Direct eviction and recompute counters are meaningful; E2E throughput attribution is explicitly withdrawn by source after time-drift controls.

Validation: h01 and h02 retained raw GSM8K 196/200 and all three needle contexts 32/32 each; xleg checkpoint validation and no fallback reported. No old b3..d02 numerical comparison is needed.

## Reproduction

Hold cross-leg Engram sharing fixed. Compare h02 at 800 GB with h01 at 1,000 GB, checking actual pool size, object evictions, computed tokens per request and KFD counters. Use h04 as the later repeat.

The retained arms also switch on the source's runtime overlay modules. Each `.pth` file imports its module when Python starts, and the module patches vLLM only when the command sets its switch (`VPD_*`, `AUX_STREAM_PRIORITY` or `VLLM_UVA_VMM`). The source launcher mounted each `.py` and `.pth` pair into the engine's site-packages. The retained pairs are the source revision's files, committed before these runs and unchanged since.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-a08-k39-engramxleg.sh](content/items/artifacts/001-a08-k39-engramxleg.sh)
- [002-a08b-k39-engramxleg-umbp800.sh](content/items/artifacts/002-a08b-k39-engramxleg-umbp800.sh)
- [009-arm.sh](content/items/artifacts/009-arm.sh)
- [017-arm.sh](content/items/artifacts/017-arm.sh)
- [dsv41-engram-cross-leg-capacity/001-engram_xleg.pth](../dsv41-engram-cross-leg-capacity/content/items/artifacts/001-engram_xleg.pth)
- [dsv41-engram-cross-leg-capacity/002-engram_xleg.py](../dsv41-engram-cross-leg-capacity/content/items/artifacts/002-engram_xleg.py)
- [dsv41-k39-trace-step-replay/vpd_steplog.pth](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.pth)
- [dsv41-k39-trace-step-replay/vpd_steplog.py](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
- [dsv41-decode-workspace-e06b/054-aux_prio.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/054-aux_prio.pth)
- [dsv41-prefill-shared-expert-aux/002-aux_prio.py](../dsv41-prefill-shared-expert-aux/content/items/artifacts/002-aux_prio.py)
- [dsv41-uva-vmm-r14/001-uva_vmm.pth](../dsv41-uva-vmm-r14/content/items/artifacts/001-uva_vmm.pth)
- [dsv41-uva-vmm-r14/002-uva_vmm.py](../dsv41-uva-vmm-r14/content/items/artifacts/002-uva_vmm.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [001-a08-k39-engramxleg.sh](content/items/artifacts/001-a08-k39-engramxleg.sh) (line 12) |
| `WIKI_PATH_002` | `source ${WIKI_PATH_002}` | [002-a08b-k39-engramxleg-umbp800.sh](content/items/artifacts/002-a08b-k39-engramxleg-umbp800.sh) (line 5) |
| `WIKI_PATH_003` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_003}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_004} VPD_STEPLOG_FLUSH_S=0 VP` | [009-arm.sh](content/items/artifacts/009-arm.sh) (line 24) |
| `WIKI_PATH_004` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_003}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_004} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [009-arm.sh](content/items/artifacts/009-arm.sh) (line 24) |
| `WIKI_PATH_005` | `# arm ${WIKI_PATH_005}` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 1) |
| `WIKI_PATH_006` | `P_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_006}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_007} VPD_STEPLOG_FLUSH_S=0 VP` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 11) |
| `WIKI_PATH_007` | `ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_006}) D_ENV_X+=(VPD_STEPLOG_DIR=${WIKI_PATH_007} VPD_STEPLOG_FLUSH_S=0 VPD_STEPLOG_BEGIN=1)` | [017-arm.sh](content/items/artifacts/017-arm.sh) (line 11) |

## Limitations

The larger pool relied on shared Engram tables. h03 and h04 expose time drift large enough to invalidate a throughput attribution.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-a08-k39-engramxleg.sh](content/items/artifacts/001-a08-k39-engramxleg.sh)
- [002-a08b-k39-engramxleg-umbp800.sh](content/items/artifacts/002-a08b-k39-engramxleg-umbp800.sh)
- [003-gsm8k.jsonl](content/items/artifacts/003-gsm8k.jsonl)
- [004-needle128k.jsonl](content/items/artifacts/004-needle128k.jsonl)
- [005-needle16k.jsonl](content/items/artifacts/005-needle16k.jsonl)
- [006-needle64k.jsonl](content/items/artifacts/006-needle64k.jsonl)
- [007-profile_export_aiperf.json](content/items/artifacts/007-profile_export_aiperf.json)
- [008-server_metrics_export.csv](content/items/artifacts/008-server_metrics_export.csv)
- [009-arm.sh](content/items/artifacts/009-arm.sh)
- [010-host-telemetry.txt.gz](content/items/artifacts/010-host-telemetry.txt.gz)
- [dsv41-engram-cross-leg-capacity/003-gsm8k.jsonl](../dsv41-engram-cross-leg-capacity/content/items/artifacts/003-gsm8k.jsonl)
- [dsv41-engram-cross-leg-capacity/004-needle128k.jsonl](../dsv41-engram-cross-leg-capacity/content/items/artifacts/004-needle128k.jsonl)
- [dsv41-engram-cross-leg-capacity/005-needle16k.jsonl](../dsv41-engram-cross-leg-capacity/content/items/artifacts/005-needle16k.jsonl)
- [dsv41-engram-cross-leg-capacity/006-needle64k.jsonl](../dsv41-engram-cross-leg-capacity/content/items/artifacts/006-needle64k.jsonl)
- [dsv41-engram-cross-leg-capacity/008-profile_export_aiperf.json](../dsv41-engram-cross-leg-capacity/content/items/artifacts/008-profile_export_aiperf.json)
- [016-server_metrics_export.csv](content/items/artifacts/016-server_metrics_export.csv)
- [017-arm.sh](content/items/artifacts/017-arm.sh)
- [dsv41-engram-cross-leg-capacity/021-host-telemetry.txt.gz](../dsv41-engram-cross-leg-capacity/content/items/artifacts/021-host-telemetry.txt.gz)
- [dsv41-engram-cross-leg-capacity/001-engram_xleg.pth](../dsv41-engram-cross-leg-capacity/content/items/artifacts/001-engram_xleg.pth)
- [dsv41-engram-cross-leg-capacity/002-engram_xleg.py](../dsv41-engram-cross-leg-capacity/content/items/artifacts/002-engram_xleg.py)
- [dsv41-k39-trace-step-replay/vpd_steplog.pth](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.pth)
- [dsv41-k39-trace-step-replay/vpd_steplog.py](../dsv41-k39-trace-step-replay/content/items/instrumentation/vpd_steplog.py)
- [dsv41-decode-workspace-e06b/054-aux_prio.pth](../dsv41-decode-workspace-e06b/content/items/artifacts/054-aux_prio.pth)
- [dsv41-prefill-shared-expert-aux/002-aux_prio.py](../dsv41-prefill-shared-expert-aux/content/items/artifacts/002-aux_prio.py)
- [dsv41-uva-vmm-r14/001-uva_vmm.pth](../dsv41-uva-vmm-r14/content/items/artifacts/001-uva_vmm.pth)
- [dsv41-uva-vmm-r14/002-uva_vmm.py](../dsv41-uva-vmm-r14/content/items/artifacts/002-uva_vmm.py)
