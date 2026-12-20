# GLM-5.2 SGLang-main host pool cgroup correctness

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:correctness` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 SGLang 1.0 main MI355X P4D4 PP4 prefill, GEM/custom Mooncake path on tested image, per-role imposed docker memory cap1,539,698 MiB, KV events on, December5.

Original run identities: `B0-hc-small-cold`, `B0-hc100-cold`, `B0-hc150-cold`, `B0-hc200-cold`, `B0-hc200-cold-rep`, `B0-hc225-cold-r2`.

## Results

Six independent cold-prefix stacks at host HiCache per-worker pool sizes40,100,150,200,200,225 GB: each 48/48, total288/288 correct under measured cgroup+KV-event conditions. Five controls with 250 GB had38,40,33,38,45 correct of48 each (194/240, 46 failures, not source typo34/194). Same-node 225 vs250 control supports size boundary.

Comparison: Independent starts with only host pool-size change; one same-node 225 GB success and 250 GB adverse control. Preserve successful runs, summarized necessary control; no unsupported KFD-corruption mechanism.

Validation: Actual cold sequential 24/24 and cold 4-way parallel24/24 per run, across 16k/66k/130k prompts. Source reports no errors total288. Previous attempts on layout/io/write-policy did not explain; KFD migration attribution explicitly retracted.

### Retained output and validation examples

- [001-engine-config.env](content/items/artifacts/001-engine-config.env)
- [002-summary.txt](content/items/artifacts/002-summary.txt)
- [003-kfd_evictions.txt](content/items/artifacts/003-kfd_evictions.txt)
- [004-engine-config.env](content/items/artifacts/004-engine-config.env)
- [005-summary.txt](content/items/artifacts/005-summary.txt)
- [006-kfd_evictions.txt](content/items/artifacts/006-kfd_evictions.txt)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [009-kfd_evictions.txt](content/items/artifacts/009-kfd_evictions.txt)
- [010-engine-config.env](content/items/artifacts/010-engine-config.env)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [012-kfd_evictions.txt](content/items/artifacts/012-kfd_evictions.txt)
- [013-engine-config.env](content/items/artifacts/013-engine-config.env)
- [014-summary.txt](content/items/artifacts/014-summary.txt)
- [015-kfd_evictions.txt](content/items/artifacts/015-kfd_evictions.txt)
- [016-engine-config.env](content/items/artifacts/016-engine-config.env)
- [017-summary.txt](content/items/artifacts/017-summary.txt)
- [018-kfd_evictions.txt](content/items/artifacts/018-kfd_evictions.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-engine-config.env](content/items/artifacts/001-engine-config.env)
- [004-engine-config.env](content/items/artifacts/004-engine-config.env)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [010-engine-config.env](content/items/artifacts/010-engine-config.env)
- [013-engine-config.env](content/items/artifacts/013-engine-config.env)
- [016-engine-config.env](content/items/artifacts/016-engine-config.env)
- [019-B0.env](content/items/artifacts/019-B0.env)
- [020-repro_cold_pd.sh](content/items/artifacts/020-repro_cold_pd.sh)
- [021-item_v2.sh](content/items/artifacts/021-item_v2.sh)
- [022-guard_gate.sh](content/items/artifacts/022-guard_gate.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `MODEL=${WIKI_PATH_001}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 4) |
| `WIKI_PATH_002` | `WORK_DIR=${WIKI_PATH_002}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 7) |
| `WIKI_PATH_003` | `PREFILL_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_003}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 32) |
| `WIKI_PATH_004` | `DECODE_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_004}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 33) |
| `WIKI_PATH_005` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_005} ${WIKI_PATH_006} ${WIKI_PATH_007}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 34) |
| `WIKI_PATH_006` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_005} ${WIKI_PATH_006} ${WIKI_PATH_007}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 34) |
| `WIKI_PATH_007` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_005} ${WIKI_PATH_006} ${WIKI_PATH_007}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 34) |
| `WIKI_PATH_008` | `export IMAGE_FILE=${WIKI_PATH_008}   # "&lt;tag&gt; &lt;tar&gt;" from build_image_main.sh` | [019-B0.env](content/items/artifacts/019-B0.env) (line 5) |
| `WIKI_PATH_009` | `_C=${WIKI_PATH_009}` | [019-B0.env](content/items/artifacts/019-B0.env) (line 13) |
| `WIKI_PATH_010` | `_P=${WIKI_PATH_010}` | [019-B0.env](content/items/artifacts/019-B0.env) (line 20) |
| `WIKI_PATH_011` | `W=${WIKI_PATH_011}` | [020-repro_cold_pd.sh](content/items/artifacts/020-repro_cold_pd.sh) (line 12) |
| `WIKI_PATH_012` | `K=$(mktemp -d ${WIKI_PATH_012}) && cp -a "$W/kit/." "$K/" && chmod -R a+rX "$K"   # node-local snapshot: kit edits never hit a running item` | [021-item_v2.sh](content/items/artifacts/021-item_v2.sh) (line 23) |
| `WIKI_PATH_014` | `-d "{\"output_dir\": \"${WIKI_PATH_014}\", \"num_steps\": ${PROFILE_STEPS:-10}, \"activities\": ${PROFILE_ACTIVITIES:-[\"GPU\"]}, \"with_stack\": ${PROFILE` | [021-item_v2.sh](content/items/artifacts/021-item_v2.sh) (line 99) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Individual raw request response files absent; actual per-stack gate results and effective engine configs retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-engine-config.env](content/items/artifacts/001-engine-config.env)
- [002-summary.txt](content/items/artifacts/002-summary.txt)
- [003-kfd_evictions.txt](content/items/artifacts/003-kfd_evictions.txt)
- [004-engine-config.env](content/items/artifacts/004-engine-config.env)
- [005-summary.txt](content/items/artifacts/005-summary.txt)
- [006-kfd_evictions.txt](content/items/artifacts/006-kfd_evictions.txt)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [008-summary.txt](content/items/artifacts/008-summary.txt)
- [009-kfd_evictions.txt](content/items/artifacts/009-kfd_evictions.txt)
- [010-engine-config.env](content/items/artifacts/010-engine-config.env)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [012-kfd_evictions.txt](content/items/artifacts/012-kfd_evictions.txt)
- [013-engine-config.env](content/items/artifacts/013-engine-config.env)
- [014-summary.txt](content/items/artifacts/014-summary.txt)
- [015-kfd_evictions.txt](content/items/artifacts/015-kfd_evictions.txt)
- [016-engine-config.env](content/items/artifacts/016-engine-config.env)
- [017-summary.txt](content/items/artifacts/017-summary.txt)
- [018-kfd_evictions.txt](content/items/artifacts/018-kfd_evictions.txt)
- [019-B0.env](content/items/artifacts/019-B0.env)
- [020-repro_cold_pd.sh](content/items/artifacts/020-repro_cold_pd.sh)
- [021-item_v2.sh](content/items/artifacts/021-item_v2.sh)
- [022-guard_gate.sh](content/items/artifacts/022-guard_gate.sh)
