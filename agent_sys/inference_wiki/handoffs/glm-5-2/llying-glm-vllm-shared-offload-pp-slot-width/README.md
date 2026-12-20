# GLM-5.2 vLLM shared offload pp slot width

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-cache` `main_propose:e2e` `method:pp` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm, PP>1 TieringOffloadingSpec, direct shared layout, Nov18–19. Upstream U11, later duplicate overlap #50653/#69348.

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

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-config.txt](content/items/artifacts/001-config.txt)
- [004-config.txt](content/items/artifacts/004-config.txt)
- [006-vllm-offload-pp.diff](content/items/artifacts/006-vllm-offload-pp.diff)
- [007-b2_agg_tier.sh](content/items/artifacts/007-b2_agg_tier.sh)
- [008-tier_probe.py](content/items/artifacts/008-tier_probe.py)
- [009-main-u11.sh](content/items/artifacts/009-main-u11.sh)
- [010-main2-u11.sh](content/items/artifacts/010-main2-u11.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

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

Qualified source execution and its necessary controls, within the original measured boundary.

- Full b2-r1 multi-PP deployment logs not located; actual focused test configs and readback outputs retained. Scope Handoff to shared-region/readback operation.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
