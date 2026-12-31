# GLM-5.2 vLLM EP fused shared-expert row localization

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:correctness` `engine:vllm` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main-kernel:moe` `main_propose:e2e` `method:ep` `model:glm-5-2` `moe:routed` `scope:aggregated` `stage:d` `workload:random`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Verify local expert-row ownership after EP fusion.

## Run and environment

GLM-5.2 vLLM v0.34 ROCm MI355X DP+EP+fused-shared-experts+AG/RS, November 18. Actual r9 validation, distinct from later main J8 and DeepSeek-V3 tests.

Original run identities: `A2-r9-epfuse`, `A2-r9-epall`, `A2-r2-ep`.

## Results

Actual r9 fixed EP fusion gate 196/200 and combined 197/200, versus prior EP gate 1/200; needle and long filler 32/32+31/32 (combined 32/32+32/32). Correctness restored in v0.34; measured EP step 53.40 ms remains slower than the non-EP configuration.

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

Use the r9 aggregate EP setup and inspect per-rank row ownership. Compare EP fusion alone with the combined AG/RS arm, then recount GSM8K, needle and filler outcomes.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [008-round.sh](content/items/artifacts/008-round.sh)
- [009-e2e-u17-ep.sh](content/items/artifacts/009-e2e-u17-ep.sh)
- [010-main2-u17.sh](content/items/artifacts/010-main2-u17.sh)
- [011-newtests-on-base-u17.sh](content/items/artifacts/011-newtests-on-base-u17.sh)
- [014-validate.sh](content/items/artifacts/014-validate.sh)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `e n=200 errors=0 correct=196/200 (0.980) bad_start=0 gar; {"file": "${WIKI_PATH_001}", "n_req": 104, "window_s": 61.0, "window_start_s": 212.9, "excluded` | [001-summary.txt](content/items/artifacts/001-summary.txt) (line 1) |
| `WIKI_PATH_002` | `e n=200 errors=0 correct=197/200 (0.985) bad_start=0 gar; {"file": "${WIKI_PATH_002}", "n_req": 104, "window_s": 58.3, "window_start_s": 213.9, "excluded` | [001-summary.txt](content/items/artifacts/001-summary.txt) (line 2) |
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

## Limitations

The earlier EP path produced incorrect answers. The repaired EP step remained slower than non-EP.

Full raw trace and original request corpus unavailable; actual r9 execution output and launch kit retained.

The broken-path control A2-r2-ep is recorded at source and not shipped: `2c533079afd3052fae4b667cfc9515dcbc9cdd44:contributor/vllm-decode-trackA-20261118/results/a2-r2/gate-ep.out:77f4485952cb2e6a1d64a265308333531201600d5251e55d94b0e8fa9b92c5fe` records stock EP with fused shared experts at smoke 0/5, GSM8K probe 1/200 (27 bad starts, all 200 answers at the length cap), needle and GSM8K-after-filler 0/32 (32 runaways each) and acceptance 1.034.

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
