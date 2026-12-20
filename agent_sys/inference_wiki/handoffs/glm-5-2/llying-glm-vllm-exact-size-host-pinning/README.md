# GLM-5.2 vLLM exact size host pinning

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:capacity` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-cache` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X PP4 prefill, private CPUOffloadingSpec; Nov19 2026. Exact-size hipHostAlloc path in final J3, earlier mmap+hostRegister overlay was different.

Original run identities: `J1-u26-hostmem`, `J3-pr-298999`, `main-300563`.

## Results

Two 20-GB buffer test: ordinary torch pin requested 37.25 GiB but committed 64.0 GiB/13.5 s; exact pin committed 37.25 GiB/7.8 s with correct GPU round-trip. J3 1.9 TB CPU tier allocated PP0–3=474.85/474.53/474.53/474.51 GB (1,898.4 GB), no OOM; stable Shmem 1,805 GiB; 3600 s score 43,269 (bundled/non-attributable).

Comparison: Two-buffer microtest compares ordinary pin and exact pin. Earlier oversized torch allocation provides only memory-bound context; do not publish failed deployment or infer throughput delta. J3 actual final implementation uses exact hipHostAlloc.

Validation: U26 main CPU offload tests 254 vs 251 and v0.34 tests 226 vs 223, no new failures; test data GPU round-trip correct. J3 prefill exact allocation log and actual successful deployment; source explicitly scopes memory improvement.

### Retained output and validation examples

- [005-pr-checks.txt](content/items/artifacts/005-pr-checks.txt)
- [006-summary.txt](content/items/artifacts/006-summary.txt)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [008-score.txt](content/items/artifacts/008-score.txt)
- [009-meminfo-before.txt](content/items/artifacts/009-meminfo-before.txt)
- [010-meminfo-after.txt](content/items/artifacts/010-meminfo-after.txt)
- [011-pr-checks.txt](content/items/artifacts/011-pr-checks.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-u26_host_mem.py](content/items/artifacts/001-u26_host_mem.py)
- [002-u26-hostmem.sh](content/items/artifacts/002-u26-hostmem.sh)
- [003-main-u26.sh](content/items/artifacts/003-main-u26.sh)
- [004-v034-u26b.sh](content/items/artifacts/004-v034-u26b.sh)
- [007-engine-config.env](content/items/artifacts/007-engine-config.env)
- [013-60909-exact-size-pinned-host-buffers.diff](content/items/artifacts/013-60909-exact-size-pinned-host-buffers.diff)
- [014-llying-001-14-60909-with-kv-offload.diff](content/items/artifacts/014-llying-001-14-60909-with-kv-offload.diff)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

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
| `WIKI_PATH_009` | `lb-u24-nokeepalive-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_009} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 1) |
| `WIKI_PATH_010` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_010} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0 --` | [007-engine-config.env](content/items/artifacts/007-engine-config.env) (line 8) |
| `WIKI_PATH_011` | `8 finish p4d4-main-u12u13u26-dplb-u24-nokeepalive-3600: analyses in ${WIKI_PATH_011}` | [011-pr-checks.txt](content/items/artifacts/011-pr-checks.txt) (line 11) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Exact raw terminal log of J1 single microtest unavailable (measured table and test script retained); J3/main run configuration and actual pinned allocation output remain.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
- [008-score.txt](content/items/artifacts/008-score.txt)
- [009-meminfo-before.txt](content/items/artifacts/009-meminfo-before.txt)
- [010-meminfo-after.txt](content/items/artifacts/010-meminfo-after.txt)
- [011-pr-checks.txt](content/items/artifacts/011-pr-checks.txt)
- [012-summary.txt](content/items/artifacts/012-summary.txt)
- [013-60909-exact-size-pinned-host-buffers.diff](content/items/artifacts/013-60909-exact-size-pinned-host-buffers.diff)
- [014-llying-001-14-60909-with-kv-offload.diff](content/items/artifacts/014-llying-001-14-60909-with-kv-offload.diff)
