# GLM-5.2 SGLang-main HiCache host pool size under a per-role container memory cap

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:correctness` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Find a HiCache host pool size that keeps cold long-prefix output correct when a per-role container memory cap is applied. This Handoff is a historical record of those runs; the deployment cannot be rebuilt from the Wiki alone.

## Run and environment

GLM-5.2 SGLang 1.0 main MI355X P4D4 PP4 prefill, GEM/custom Mooncake path on tested image, KV events on, December 5; local test with a per-role docker memory cap of 1,539,698 MiB applied. The cap is not an InferenceX evaluation constraint: the InferenceX PR 5138 recipe runs 250 GB per stage with no worker memory cap, and the author kept 250 GB (D28).

Original run identities: `B0-hc-small-cold`, `B0-hc100-cold`, `B0-hc150-cold`, `B0-hc200-cold`, `B0-hc200-cold-rep`, `B0-hc225-cold-r2`.

Control run identities (required controls, not admitted arms): `B0-cold`, `B0-hc250-ctl-cold`, `B0-nocap-cold`.

## Results

Six independent cold-prefix stacks at host HiCache per-worker pool sizes 40,100,150,200,200,225 GB: each 48/48, total 288/288 correct under measured cgroup+KV-event conditions. Five 250 GB stacks under the same cap and KV events had errors: the baseline 38/48, three that also changed one HiCache setting (write_through 40/48, direct IO 33/48, layer_first 38/48) and a same-node control for the 225 GB stack 45/48 (194/240 correct, 46 failures; the source's '34 of 194' contradicts its per-stack counts). Same-node 225 vs 250 GB supports the size boundary under the cap; on the baseline's node the 250 GB stack without the per-role caps passed 48/48.

Comparison: Each passing stack changed only the host pool size from the 250 GB baseline; three of the five 250 GB stacks with errors also changed one HiCache setting. Same-node contrasts: 225 GB 48/48 against 250 GB 45/48, and 250 GB with the caps 38/48 against 48/48 without them. The 250 GB baseline, the same-node 250 GB control and the uncapped 250 GB stack are retained as control files; the three 250 GB stacks that also changed a HiCache setting are summarized from the source run log. No KFD-corruption mechanism is claimed.

Validation: Actual cold sequential 24/24 and cold 4-way parallel 24/24 per run, across 16k/66k/130k prompts. Source reports no errors total 288. Previous attempts on layout/io/write-policy did not explain; KFD migration attribution explicitly retracted.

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

### Retained controls

The three 250 GB stacks that the size boundary rests on are retained as required controls, not as admitted arms. The pool is the per-worker HiCache pool in host (CPU) memory, and the caps are the per-role docker limits on host memory. Each control keeps its effective engine config, its probe summary and its KFD eviction summary.

- `B0-cold`, the 250 GB baseline with the caps on node-001, the node of the 40 to 200 GB stacks: 19/24 sequential and 19/24 four-way (38/48). [025-engine-config.env](content/items/artifacts/025-engine-config.env), [026-summary.txt](content/items/artifacts/026-summary.txt), [027-kfd_evictions.txt](content/items/artifacts/027-kfd_evictions.txt)
- `B0-hc250-ctl-cold`, 250 GB with the caps on node-002, the node of the 225 GB stack: 23/24 and 22/24 (45/48). [028-engine-config.env](content/items/artifacts/028-engine-config.env), [029-summary.txt](content/items/artifacts/029-summary.txt), [030-kfd_evictions.txt](content/items/artifacts/030-kfd_evictions.txt)
- `B0-nocap-cold`, 250 GB without the caps on node-001, the node of `B0-cold`: 24/24 and 24/24 (48/48). [031-engine-config.env](content/items/artifacts/031-engine-config.env), [032-summary.txt](content/items/artifacts/032-summary.txt), [033-kfd_evictions.txt](content/items/artifacts/033-kfd_evictions.txt)

## Reproduction

The measured runs cannot be rebuilt from the Wiki alone. The deployment kit and helper scripts that 021-item_v2.sh drives, the image build and the patched Infera wrapper that 019-B0.env mounts are not shipped. [content/result.json](content/result.json) lists each of them under `missing` with its source revision, path and SHA-256; the wrapper files are not in the source revision.

The probe that produced the gates is retained. For each stack, 021-item_v2.sh (kind `cold`) started the deployment under the cap with KV events on and ran [023-cold.sh](content/items/artifacts/023-cold.sh) twice, first with `COLD_PAR=1` and then with `COLD_PAR=4`. 023-cold.sh runs [024-cold_prefix.py](content/items/artifacts/024-cold_prefix.py) against the router's `/v1/chat/completions`. Each pass sends 3 lengths x 8 needles: `COLD_LENGTHS` of 1500, 6000 and 12000 filler lines (about 16k, 66k and 130k tokens) and `COLD_REPEATS=8`, with a fresh needle code and filler for every request, temperature 0 and at most 48 output tokens. A request passes only when the reply equals its code, and a stack passed with 24/24 in each pass. Both passes use the probe's fixed random seed, so the four-way pass resends the same 24 prompts to the same stack.

To run the probe against another deployment, call `COLD_PAR=1 python3 024-cold_prefix.py ROUTER_URL MODEL OUT_DIR` and then the same command with `COLD_PAR=4`. Compare stacks that differ only in the host pool size under the same cap and KV-event setting, and check the same-node 225 and 250 GB contrast separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-engine-config.env](content/items/artifacts/001-engine-config.env)
- [004-engine-config.env](content/items/artifacts/004-engine-config.env)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [010-engine-config.env](content/items/artifacts/010-engine-config.env)
- [013-engine-config.env](content/items/artifacts/013-engine-config.env)
- [016-engine-config.env](content/items/artifacts/016-engine-config.env)
- [019-B0.env](content/items/artifacts/019-B0.env)
- [021-item_v2.sh](content/items/artifacts/021-item_v2.sh)
- [022-guard_gate.sh](content/items/artifacts/022-guard_gate.sh)
- [023-cold.sh](content/items/artifacts/023-cold.sh)
- [024-cold_prefix.py](content/items/artifacts/024-cold_prefix.py)
- [025-engine-config.env](content/items/artifacts/025-engine-config.env)
- [028-engine-config.env](content/items/artifacts/028-engine-config.env)
- [031-engine-config.env](content/items/artifacts/031-engine-config.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `MODEL=${WIKI_PATH_001}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 4) |
| `WIKI_PATH_002` | `WORK_DIR=${WIKI_PATH_002}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 7) |
| `WIKI_PATH_003` | `PREFILL_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_003}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 32) |
| `WIKI_PATH_004` | `DECODE_ENV_EXTRA=MC_CUSTOM_TOPO_JSON=${WIKI_PATH_004}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 33) |
| `WIKI_PATH_005` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_005} ${WIKI_PATH_006} ${WIKI_PATH_007}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 34) |
| `WIKI_PATH_006` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_005} ${WIKI_PATH_006} ${WIKI_PATH_007}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 34) |
| `WIKI_PATH_007` | `ENGINE_MOUNT_EXTRA=${WIKI_PATH_005} ${WIKI_PATH_006} ${WIKI_PATH_007}` | [001-engine-config.env](content/items/artifacts/001-engine-config.env) (line 34) |
| `WIKI_PATH_008` | `export IMAGE_FILE=${WIKI_PATH_008} # "<tag> <tar>" from build_image_main.sh` | [019-B0.env](content/items/artifacts/019-B0.env) (line 5) |
| `WIKI_PATH_009` | `_C=${WIKI_PATH_009}` | [019-B0.env](content/items/artifacts/019-B0.env) (line 13) |
| `WIKI_PATH_010` | `_P=${WIKI_PATH_010}` | [019-B0.env](content/items/artifacts/019-B0.env) (line 20) |
| `WIKI_PATH_011` | `W=${WIKI_PATH_011}` | [021-item_v2.sh](content/items/artifacts/021-item_v2.sh) (line 11) |

## Limitations

The 225 GB result applies to the measured worker layout with the cap and KV events on. No causal link from KFD migration to corruption was established. The cap was a local test setting: the InferenceX PR 5138 recipe runs 250 GB per stage with no worker memory cap, and the author kept 250 GB and stopped this line (D28). The 200 GB pool scored 46,461 against 46,337 tok/s/GPU for 250 GB at C104 on the same node, both with the caps (+0.3%, within the source's ±1% baseline drift); it was a reference run, not a target configuration.

Individual raw request response files absent; actual per-stack gate results and effective engine configs retained.

The deployment kit, its helper scripts, the image build and the patched Infera wrapper are not shipped, so the runs cannot be rebuilt from the Wiki alone; content/result.json lists their source locators. The source also planned an official-image cold-prefix repro (`scripts/repro_cold_pd.sh`: stock image, Mooncake TCP, 16 needles per length, no memory cap). It was deferred because the failures were tied to the cap, and the line stopped (D28) before it ran; it is not retained.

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
- [021-item_v2.sh](content/items/artifacts/021-item_v2.sh)
- [022-guard_gate.sh](content/items/artifacts/022-guard_gate.sh)
- [023-cold.sh](content/items/artifacts/023-cold.sh)
- [024-cold_prefix.py](content/items/artifacts/024-cold_prefix.py)
- [025-engine-config.env](content/items/artifacts/025-engine-config.env)
- [026-summary.txt](content/items/artifacts/026-summary.txt)
- [027-kfd_evictions.txt](content/items/artifacts/027-kfd_evictions.txt)
- [028-engine-config.env](content/items/artifacts/028-engine-config.env)
- [029-summary.txt](content/items/artifacts/029-summary.txt)
- [030-kfd_evictions.txt](content/items/artifacts/030-kfd_evictions.txt)
- [031-engine-config.env](content/items/artifacts/031-engine-config.env)
- [032-summary.txt](content/items/artifacts/032-summary.txt)
- [033-kfd_evictions.txt](content/items/artifacts/033-kfd_evictions.txt)
