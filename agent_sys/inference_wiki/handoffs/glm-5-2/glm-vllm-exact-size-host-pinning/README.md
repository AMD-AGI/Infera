# GLM-5.2 vLLM exact-size host pinning for the CPU KV tier

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Compare requested and committed bytes for CPU KV pinning.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X PP4 prefill, private CPUOffloadingSpec; Nov 19 2026. Exact-size hipHostAlloc path in final J3, earlier mmap+hostRegister overlay was different. The AgentX timing used simulated acceptance 2.99.

Original run identities: `J1-u26-hostmem`, `J3`, `main-repeat`.

## Results

Two 20-GB buffer test: ordinary torch pin requested 37.25 GiB but committed 64.0 GiB/13.5 s; exact pin committed 37.25 GiB/7.8 s with correct GPU round-trip. J3 1.9 TB CPU tier allocated PP0–3=474.85/474.53/474.53/474.51 GB (1,898.4 GB), no OOM; stable Shmem 1,805 GiB; 3600 s score 43,269 (bundled/non-attributable).

Comparison: Two-buffer microtest compares ordinary pin and exact pin. Earlier oversized torch allocation provides only memory-bound context. J3 actual final implementation uses exact hipHostAlloc.

Validation: U26 main CPU offload tests 254 vs 251 and v0.34 tests 226 vs 223, no new failures; test data GPU round-trip correct. J3 prefill exact allocation log and actual successful deployment; source explicitly scopes memory improvement.

### Retained output and validation examples

- [005-pr-checks.txt](content/items/artifacts/005-pr-checks.txt)
- [006-summary.txt](content/items/artifacts/006-summary.txt)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [009-meminfo-before.txt](content/items/artifacts/009-meminfo-before.txt)
- [010-meminfo-after.txt](content/items/artifacts/010-meminfo-after.txt)
- [011-pr-checks.txt](content/items/artifacts/011-pr-checks.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)

## Reproduction

Allocate two 20 GB buffers with both allocators, verify GPU round-trip data and record committed bytes and elapsed time. Check J3 stage allocations separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-u26_host_mem.py](content/items/artifacts/001-u26_host_mem.py)
- [002-u26-hostmem.sh](content/items/artifacts/002-u26-hostmem.sh)
- [003-main-u26.sh](content/items/artifacts/003-main-u26.sh)
- [004-v034-u26b.sh](content/items/artifacts/004-v034-u26b.sh)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [013-60909-exact-size-pinned-host-buffers.diff](content/items/artifacts/013-60909-exact-size-pinned-host-buffers.diff)
- [vllm-p4d4-c152-reproduction/contributor-001-14-60909-with-kv-offload.diff](../vllm-p4d4-c152-reproduction/content/items/code/patches/vllm/contributor-001-14-60909-with-kv-offload.diff)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `# key: git -C ${WIKI_PATH_001} rev-parse HEAD` | [002-u26-hostmem.sh](content/items/artifacts/002-u26-hostmem.sh) (line 4) |
| `WIKI_PATH_002` | `# key: sha256sum ${WIKI_PATH_002}` | [002-u26-hostmem.sh](content/items/artifacts/002-u26-hostmem.sh) (line 5) |
| `WIKI_PATH_003` | `. ${WIKI_PATH_003}` | [002-u26-hostmem.sh](content/items/artifacts/002-u26-hostmem.sh) (line 6) |
| `WIKI_PATH_004` | `# key: git -C ${WIKI_PATH_004} rev-parse HEAD` | [003-main-u26.sh](content/items/artifacts/003-main-u26.sh) (line 3) |
| `WIKI_PATH_005` | `# key: git -C ${WIKI_PATH_005} rev-parse HEAD` | [003-main-u26.sh](content/items/artifacts/003-main-u26.sh) (line 4) |
| `WIKI_PATH_006` | `# key: sha256sum ${WIKI_PATH_006}` | [003-main-u26.sh](content/items/artifacts/003-main-u26.sh) (line 5) |
| `WIKI_PATH_007` | `# key: git -C ${WIKI_PATH_007} rev-parse HEAD` | [004-v034-u26b.sh](content/items/artifacts/004-v034-u26b.sh) (line 4) |
| `WIKI_PATH_008` | `. ${WIKI_PATH_008}` | [004-v034-u26b.sh](content/items/artifacts/004-v034-u26b.sh) (line 8) |
| `WIKI_PATH_009` | `lb-u24-nokeepalive-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_009} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |
| `WIKI_PATH_010` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_010} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 8) |
| `WIKI_PATH_011` | `8 finish p4d4-main-u12u13u26-dplb-u24-nokeepalive-3600: analyses in ${WIKI_PATH_011}` | [011-pr-checks.txt](content/items/artifacts/011-pr-checks.txt) (line 11) |

## Limitations

The earlier mmap implementation differs from the final hipHostAlloc allocator. The 1.9 TB deployment is a memory test outside a smaller evaluation budget. After J3's forced teardown (`docker rm -f`), the retained `010-meminfo-after.txt` still showed 1,547 GiB of Shmem 30 s later, the last reading; the source left the release unverified. It reports that after an earlier OOM about 1.3 TB of Shmem drained to 8 GB within 2.5 min, and that in a separate Track B run about 1.27 TB stayed pinned after a crash, so the next run was OOM-killed. Check Shmem in /proc/meminfo before redeploying a large pinned tier.

Exact raw terminal log of J1 single microtest unavailable (measured table and test script retained); J3/main run configuration and actual pinned allocation output remain.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-u26_host_mem.py](content/items/artifacts/001-u26_host_mem.py)
- [002-u26-hostmem.sh](content/items/artifacts/002-u26-hostmem.sh)
- [003-main-u26.sh](content/items/artifacts/003-main-u26.sh)
- [004-v034-u26b.sh](content/items/artifacts/004-v034-u26b.sh)
- [005-pr-checks.txt](content/items/artifacts/005-pr-checks.txt)
- [006-summary.txt](content/items/artifacts/006-summary.txt)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [009-meminfo-before.txt](content/items/artifacts/009-meminfo-before.txt)
- [010-meminfo-after.txt](content/items/artifacts/010-meminfo-after.txt)
- [011-pr-checks.txt](content/items/artifacts/011-pr-checks.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-60909-exact-size-pinned-host-buffers.diff](content/items/artifacts/013-60909-exact-size-pinned-host-buffers.diff)
- [vllm-p4d4-c152-reproduction/contributor-001-14-60909-with-kv-offload.diff](../vllm-p4d4-c152-reproduction/content/items/code/patches/vllm/contributor-001-14-60909-with-kv-offload.diff)
