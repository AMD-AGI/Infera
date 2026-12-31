# GLM-5.2 SGLang-main HiCache host pool size under a per-role container memory cap

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `bottleneck:correctness` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Find a HiCache host pool size that keeps cold long-prefix output correct when a per-role container memory cap is applied. This Handoff is a historical record of those runs. It also holds the deployment kit and the engine image recipe of the SGLang-main GLM-5.2 runs; the patched Infera wrapper that the runs mounted is not retained, so the deployment cannot be rebuilt exactly.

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

The deployment kit and helper scripts that 021-item_v2.sh drives and the engine image are rebuilt below from Infera main, public upstream commits and the files under `content/items/code/`; [SOURCE.json](SOURCE.json) records the SHA-256 of each original file. The patched Infera wrapper that 019-B0.env mounts (lines 17-21) is not retained and is not in the source revision ([content/result.json](content/result.json) `missing`). 019-B0.env (lines 17-18) records that the wrapper of Infera main d144ac1f registers one decode endpoint instead of one per attention-DP rank, so the router of a deployment rebuilt without the patch cannot pick decode DP ranks as in the measured runs.

The probe that produced the gates is retained. For each stack, 021-item_v2.sh (kind `cold`) started the deployment under the cap with KV events on and ran [023-cold.sh](content/items/artifacts/023-cold.sh) twice, first with `COLD_PAR=1` and then with `COLD_PAR=4`. 023-cold.sh runs [024-cold_prefix.py](content/items/artifacts/024-cold_prefix.py) against the router's `/v1/chat/completions`. Each pass sends 3 lengths x 8 needles: `COLD_LENGTHS` of 1500, 6000 and 12000 filler lines (about 16k, 66k and 130k tokens) and `COLD_REPEATS=8`, with a fresh needle code and filler for every request, temperature 0 and at most 48 output tokens. A request passes only when the reply equals its code, and a stack passed with 24/24 in each pass. Both passes use the probe's fixed random seed, so the four-way pass resends the same 24 prompts to the same stack.

To run the probe against another deployment, call `COLD_PAR=1 python3 024-cold_prefix.py ROUTER_URL MODEL OUT_DIR` and then the same command with `COLD_PAR=4`. Compare stacks that differ only in the host pool size under the same cap and KV-event setting, and check the same-node 225 and 250 GB contrast separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Deployment kit

021-item_v2.sh works in a directory `W` (its line 11) that holds `kit/`, `config/` and `scripts/`:

1. `kit/`: copy `examples/sglang_2p1d_glm5.2` of Infera main at `63d03de9ee50ab39e12f006a161002cf008b40cb` (the same files are on main through 62b540553 and in release tags v0.3.3 and v0.3.4), apply [sglang_2p1d_glm5.2-to-kit.diff](content/items/code/kit/sglang_2p1d_glm5.2-to-kit.diff) inside it with `patch -p1`, and add [023-cold.sh](content/items/artifacts/023-cold.sh) and [024-cold_prefix.py](content/items/artifacts/024-cold_prefix.py) as `engine/cold.sh` and `engine/cold_prefix.py`. The diff changes env.sh and engine/common.sh, up.sh, worker.sh, down.sh, smoke.sh, smoke.py and agentx/agentx.sh and adds engine/agentx/summarize.py; engine/eval.sh and agentx/constraints.txt stay as on main. The kit files that item_v2.sh uses then equal the source kit's, except one aliased line each in env.sh (a comment) and engine/worker.sh (the KF switches of the `RECIPE=pr235` path; these runs set `RECIPE=main`). The kit's default `RECIPE=pr235` mounts patches, aiter tables and kernels that exist only in the unmerged Infera PR #235, which the Wiki does not ship; set `RECIPE=main` as every recorded run did; the kit's own README.md and agentx/sweep.sh, which item_v2.sh does not use, are not rebuilt.
2. `config/`: [site.env](content/items/code/kit/config/site.env) with its aliased site paths replaced, the variant file ([019-B0.env](content/items/artifacts/019-B0.env) as `B0.env`; each run's effective values are in its engine-config.env) and the two Mooncake topologies that 019-B0.env names. In `topo-prefill.json`, `hip:0` to `hip:3` map to `ionic_0` to `ionic_3`, one NIC each, in the form `{"hip:0": [["ionic_0"], []]}`; in `topo-decode.json` they map to `ionic_4` to `ionic_7`. Both map `cpu:0` to `ionic_0`-`ionic_3` and `cpu:1` to `ionic_4`-`ionic_7`.
3. `scripts/`: [stage_model.sh](content/items/code/kit/scripts/stage_model.sh), host_telemetry.sh and kfd_evict_summary.py as retained in [glm-vllm-kfd-eviction-event-diagnosis](../glm-vllm-kfd-eviction-event-diagnosis/README.md) (004-host_telemetry.sh and 003-kfd_evict_summary.py, the same source files with one comment line aliased), and 021-item_v2.sh and 022-guard_gate.sh as `item_v2.sh` and `guard_gate.sh`.

### Engine image

The runs used `infera-sglang:main-rocm10-mi35x-20261203-mc86079da0-infd144ac1f`, which is not published. [Dockerfile.main](content/items/code/image/Dockerfile.main), two of whose comment lines are aliased, rebuilds it with `docker build --build-arg BASE_IMAGE=<base> -f Dockerfile.main <context>` from these inputs:

- Base: `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261203`, digest `sha256:2648b731edd8c2228d4eb636b251fb0dd1fb0124ef817e37f5a9377966cbec58`, SGLang 22b626be16.
- `mc-pkg/`: Mooncake from [kvcache-ai/Mooncake PR #5584](https://github.com/kvcache-ai/Mooncake/pull/5584) at `86079da0e5d9ac6afe18a3e837b44263d7aeb9bc`, built inside the base image for gfx950 with `cmake -DUSE_HIP=ON -DUSE_HIP_DMABUF=ON -DUSE_ETCD=OFF -DENABLE_MULTI_PROTOCOL=ON -DWITH_STORE=OFF -DWITH_STORE_RUST=OFF -DBUILD_UNIT_TESTS=ON -DUSE_TENT=ON -DBUILD_EXAMPLES=OFF -DCMAKE_HIP_ARCHITECTURES=gfx950 -GNinja` and `ninja engine build_hip_gem_allocator`; it holds the `engine.cpython-*.so` module, the shared libraries of that build that the module links, `hip_gem_allocator.so` and `mooncake-integration/allocator.py`.
- `sglang-50938.python.diff`: `git diff fbb46d0fab56dee88e37ee31adda5572c81ed38c 1baeba176c6342a56475989bb11b5606c267d509 -- python/` in sgl-project/sglang, the python changes of [PR #50938](https://github.com/sgl-project/sglang/pull/50938) at its head.
- `pyproject.toml`, `README.md`, `infera/`, `rust/` and `deploy/docker/scripts/infera_inject_host_ionic.sh` of Infera main `d144ac1f4830410ab879566bbd13e402364fcb80`.

The tag names the inputs: `main-<base tag without v1.0.0->-mc<Mooncake commit>-inf<Infera commit>`. The build also fetches apt packages, a Rust toolchain and the libionic package, so a rebuild matches the tested image's inputs, not its bytes. The recipe was not built during publication.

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
- [kit/sglang_2p1d_glm5.2-to-kit.diff](content/items/code/kit/sglang_2p1d_glm5.2-to-kit.diff)
- [kit/config/site.env](content/items/code/kit/config/site.env)
- [kit/scripts/stage_model.sh](content/items/code/kit/scripts/stage_model.sh)
- [image/Dockerfile.main](content/items/code/image/Dockerfile.main)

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

The patched Infera wrapper is not retained, so the runs cannot be rebuilt exactly; content/result.json gives its source locator. The deployment kit and the engine image are rebuilt from Infera main, public upstream commits and the retained copies (Reproduction). The source also planned an official-image cold-prefix repro (`scripts/repro_cold_pd.sh`: stock image, Mooncake TCP, 16 needles per length, no memory cap). It was deferred because the failures were tied to the cap, and the line stopped (D28) before it ran; it is not retained.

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
- [Attribution and license notice](content/items/code/NOTICE.md)
- [kit/sglang_2p1d_glm5.2-to-kit.diff](content/items/code/kit/sglang_2p1d_glm5.2-to-kit.diff), Infera main's example to the deployment kit
- [kit/config/site.env](content/items/code/kit/config/site.env)
- [kit/scripts/stage_model.sh](content/items/code/kit/scripts/stage_model.sh)
- [image/Dockerfile.main](content/items/code/image/Dockerfile.main)
