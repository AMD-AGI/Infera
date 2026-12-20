# GLM-5.2 vLLM ep shared expert row localization

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:correctness` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:moe` `main_propose:e2e` `method:ep` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X DP+EP+fused-shared-experts+AG/RS, November18. Actual r9 validation, distinct from later main J8 and DeepSeek-V3 tests.

Original run identities: `A2-r9-epfuse`, `A2-r9-epall`.

## Results

Actual r9 fixed EP fusion gate196/200 and combined197/200, versus prior EP gate1/200; needle and long filler32/32+31/32 (combined32/32+32/32). Correctness restored in v0.34; measured EP step53.40 ms remains slower than the non-EP configuration.

Comparison: Old EP fusion with source-local marks versus patched localize-after-gather. r9 output actual fixed path, baseline failure as necessary minimal control. J8 report separate main implementation, later #69616 merged.

Validation: r9 actual original gate/window/check output retained. Correctness before/after as in source, comparator is the original previous broken path. No new performance gain.

### Retained output and validation examples

- [001-summary.txt](content/items/artifacts/001-summary.txt)
- [002-check-epfuse.txt](content/items/artifacts/002-check-epfuse.txt)
- [003-check-epall.txt](content/items/artifacts/003-check-epall.txt)
- [004-gate-epfuse.out](content/items/artifacts/004-gate-epfuse.out)
- [005-gate-epall.out](content/items/artifacts/005-gate-epall.out)
- [006-window-epfuse-bench.json](content/items/artifacts/006-window-epfuse-bench.json)
- [007-window-epall-bench.json](content/items/artifacts/007-window-epall-bench.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [008-round.sh](content/items/artifacts/008-round.sh)
- [009-e2e-u17-ep.sh](content/items/artifacts/009-e2e-u17-ep.sh)
- [010-main2-u17.sh](content/items/artifacts/010-main2-u17.sh)
- [011-newtests-on-base-u17.sh](content/items/artifacts/011-newtests-on-base-u17.sh)
- [014-validate.sh](content/items/artifacts/014-validate.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `e n=200 errors=0 correct=196/200 (0.980) bad_start=0 gar; {"file": "${WIKI_PATH_001}", "n_req": 104, "window_s": 61.0, "window_start_s": 212.9, "excluded_s` | [001-summary.txt](content/items/artifacts/001-summary.txt) (line 1) |
| `WIKI_PATH_002` | `e n=200 errors=0 correct=197/200 (0.985) bad_start=0 gar; {"file": "${WIKI_PATH_002}", "n_req": 104, "window_s": 58.3, "window_start_s": 213.9, "excluded_s` | [001-summary.txt](content/items/artifacts/001-summary.txt) (line 2) |
| `WIKI_PATH_003` | `R=${R:-${WIKI_PATH_003}}` | [008-round.sh](content/items/artifacts/008-round.sh) (line 9) |
| `WIKI_PATH_004` | `# key: git -C ${WIKI_PATH_004} rev-parse HEAD` | [009-e2e-u17-ep.sh](content/items/artifacts/009-e2e-u17-ep.sh) (line 6) |
| `WIKI_PATH_005` | `# key: git -C ${WIKI_PATH_005} rev-parse HEAD` | [009-e2e-u17-ep.sh](content/items/artifacts/009-e2e-u17-ep.sh) (line 7) |
| `WIKI_PATH_006` | `# key: sha256sum ${WIKI_PATH_006} ${WIKI_PATH_007}` | [009-e2e-u17-ep.sh](content/items/artifacts/009-e2e-u17-ep.sh) (line 8) |
| `WIKI_PATH_007` | `# key: sha256sum ${WIKI_PATH_006} ${WIKI_PATH_007}` | [009-e2e-u17-ep.sh](content/items/artifacts/009-e2e-u17-ep.sh) (line 8) |
| `WIKI_PATH_008` | `. ${WIKI_PATH_008}` | [009-e2e-u17-ep.sh](content/items/artifacts/009-e2e-u17-ep.sh) (line 9) |
| `WIKI_PATH_009` | `# key: sha256sum ${WIKI_PATH_009}` | [010-main2-u17.sh](content/items/artifacts/010-main2-u17.sh) (line 6) |
| `WIKI_PATH_010` | `W=${WIKI_PATH_010}` | [014-validate.sh](content/items/artifacts/014-validate.sh) (line 9) |
| `WIKI_PATH_011` | `PR=${WIKI_PATH_011}` | [014-validate.sh](content/items/artifacts/014-validate.sh) (line 10) |
| `WIKI_PATH_012` | `MODEL=${WIKI_PATH_012}` | [014-validate.sh](content/items/artifacts/014-validate.sh) (line 13) |
| `WIKI_PATH_013` | `flock ${WIKI_PATH_013} docker run -d --name "$1" --network host --ipc host --shm-size 32g \` | [014-validate.sh](content/items/artifacts/014-validate.sh) (line 40) |
| `WIKI_PATH_014` | `ll -q pytest pytest-asyncio tblib &gt;/dev/null 2&gt;&1; cp -r /src-tests ${WIKI_PATH_014}; cd /tmp &&` | [014-validate.sh](content/items/artifacts/014-validate.sh) (line 71) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- Full raw trace and original request corpus unavailable; actual r9 execution output and launch kit retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-summary.txt](content/items/artifacts/001-summary.txt)
- [002-check-epfuse.txt](content/items/artifacts/002-check-epfuse.txt)
- [003-check-epall.txt](content/items/artifacts/003-check-epall.txt)
- [004-gate-epfuse.out](content/items/artifacts/004-gate-epfuse.out)
- [005-gate-epall.out](content/items/artifacts/005-gate-epall.out)
- [006-window-epfuse-bench.json](content/items/artifacts/006-window-epfuse-bench.json)
- [007-window-epall-bench.json](content/items/artifacts/007-window-epall-bench.json)
- [008-round.sh](content/items/artifacts/008-round.sh)
- [009-e2e-u17-ep.sh](content/items/artifacts/009-e2e-u17-ep.sh)
- [010-main2-u17.sh](content/items/artifacts/010-main2-u17.sh)
- [011-newtests-on-base-u17.sh](content/items/artifacts/011-newtests-on-base-u17.sh)
- [014-validate.sh](content/items/artifacts/014-validate.sh)
