# GLM-5.2 vLLM shared offload region slot width across uneven PP stages

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:vllm` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main-kernel:kv-cache` `main_propose:e2e` `method:pp` `model:glm-5-2` `moe:routed` `scope:aggregated` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Validate a shared offload region across uneven pipeline stages.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm, PP>1 TieringOffloadingSpec, direct shared layout, Nov 18–19. Upstream U11, later duplicate overlap #50653/#69348.

Original run identities: `B2-agg-fix`, `B2-agg-cpuspec`, `b2-r1-TieringOffloadingSpec`.

## Results

PP-stage worker bytes per block 796,416 / 779,520 / 779,520 / 742,656. Unifying slot width to maximum stage allows shared region consistent size and readback 9/9; PP4 workers attach one 1,250 GB shared region at +2–7% memory overhead.

Comparison: Original stage-dependent shared-region sizing versus uniform max-width config; regular CPUOffloadingSpec readback control. Filesystem tier path only a mechanism test and is excluded from AgentX eligible performance recipes.

Validation: Actual b2 agg fix and cpuspec `probe.jsonl` results + `metrics.txt` retained; U11 source documents 9/9 readback and successful 4 PP worker region join.

### Retained output and validation examples

- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-metrics.txt](content/items/artifacts/002-metrics.txt)
- [003-probe.jsonl](content/items/artifacts/003-probe.jsonl)
- [004-config.txt](content/items/artifacts/004-config.txt)
- [005-probe.jsonl](content/items/artifacts/005-probe.jsonl)
- [006-vllm-offload-pp.diff](content/items/artifacts/006-vllm-offload-pp.diff)
- [008-tier_probe.py](content/items/artifacts/008-tier_probe.py)

## Reproduction

Calculate bytes per block on each stage and choose the maximum slot width for every worker. Check the four attach sizes, readback results and memory overhead.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [004-config.txt](content/items/artifacts/004-config.txt)
- [006-vllm-offload-pp.diff](content/items/artifacts/006-vllm-offload-pp.diff)
- [007-b2_agg_tier.sh](content/items/artifacts/007-b2_agg_tier.sh) (engine image: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md))
- [008-tier_probe.py](content/items/artifacts/008-tier_probe.py)
- [009-main-u11.sh](content/items/artifacts/009-main-u11.sh)
- [010-main2-u11.sh](content/items/artifacts/010-main2-u11.sh)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `mounts: ${WIKI_PATH_001} ${WIKI_PATH_002} ${WIKI_PATH_003} ${WIKI_PATH_004}` | [001-config.txt](content/items/artifacts/001-config.txt) (line 3) |
| `WIKI_PATH_002` | `mounts: ${WIKI_PATH_001} ${WIKI_PATH_002} ${WIKI_PATH_003} ${WIKI_PATH_004}` | [001-config.txt](content/items/artifacts/001-config.txt) (line 3) |
| `WIKI_PATH_003` | `mounts: ${WIKI_PATH_001} ${WIKI_PATH_002} ${WIKI_PATH_003} ${WIKI_PATH_004}` | [001-config.txt](content/items/artifacts/001-config.txt) (line 3) |
| `WIKI_PATH_004` | `mounts: ${WIKI_PATH_001} ${WIKI_PATH_002} ${WIKI_PATH_003} ${WIKI_PATH_004}` | [001-config.txt](content/items/artifacts/001-config.txt) (line 3) |
| `WIKI_PATH_005` | `R=${R:-${WIKI_PATH_005}}` | [007-b2_agg_tier.sh](content/items/artifacts/007-b2_agg_tier.sh) (line 9) |
| `WIKI_PATH_006` | `KVFS=${WIKI_PATH_006}` | [007-b2_agg_tier.sh](content/items/artifacts/007-b2_agg_tier.sh) (line 15) |
| `WIKI_PATH_007` | `# key: git -C ${WIKI_PATH_007} rev-parse HEAD` | [009-main-u11.sh](content/items/artifacts/009-main-u11.sh) (line 3) |
| `WIKI_PATH_008` | `# key: git -C ${WIKI_PATH_008} rev-parse HEAD` | [009-main-u11.sh](content/items/artifacts/009-main-u11.sh) (line 4) |
| `WIKI_PATH_009` | `. ${WIKI_PATH_009}` | [009-main-u11.sh](content/items/artifacts/009-main-u11.sh) (line 7) |
| `WIKI_PATH_010` | `# key: git -C ${WIKI_PATH_010} rev-parse HEAD` | [010-main2-u11.sh](content/items/artifacts/010-main2-u11.sh) (line 5) |
| `WIKI_PATH_011` | `# key: sha256sum ${WIKI_PATH_011}` | [010-main2-u11.sh](content/items/artifacts/010-main2-u11.sh) (line 6) |

## Limitations

A correct single-stage layout does not imply compatible offsets across unequal PP stages. The measured benefit is working shared storage.

The full b2-r1 multi-PP logs are unavailable. The focused test configurations and readback outputs survive.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-config.txt](content/items/artifacts/001-config.txt)
- [002-metrics.txt](content/items/artifacts/002-metrics.txt)
- [003-probe.jsonl](content/items/artifacts/003-probe.jsonl)
- [004-config.txt](content/items/artifacts/004-config.txt)
- [005-probe.jsonl](content/items/artifacts/005-probe.jsonl)
- [006-vllm-offload-pp.diff](content/items/artifacts/006-vllm-offload-pp.diff)
- [007-b2_agg_tier.sh](content/items/artifacts/007-b2_agg_tier.sh)
- [008-tier_probe.py](content/items/artifacts/008-tier_probe.py)
- [009-main-u11.sh](content/items/artifacts/009-main-u11.sh)
- [010-main2-u11.sh](content/items/artifacts/010-main2-u11.sh)
