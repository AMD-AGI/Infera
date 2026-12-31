# GLM-5.2 vLLM non-EP shared-expert fusion and decode step cost

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:vllm` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `main-kernel:moe` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:aggregated` `stage:d` `workload:random`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Measure the cost of disabling fusion on the non-EP shared-expert path.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X DP4 non-EP, MTP3 synthetic decode window, same source test series. Scope measured component step cost.

Original run identities: `A2-r5-nofuse`, `TrackA-stock-non-EP`, `A2-r1-base`, `A2-r1-agrs`, `A2-r3-agrs3`, `A2-r4-agrs4`.

## Results

Non-EP fusion-on baseline ~52.9 ms per decode step; non-EP shared-expert fusion off 55.33 ms (+2.4 ms). Four fusion-on decode windows of the same series measured 52.98, 52.98, 52.89 and 52.86 ms (r1 stock, then r1, r3 and r4 with an AG/RS overlay that did not engage). EP path without fusion is a different, slower route and excluded.

Comparison: Non-EP fusion on versus off; separately validated source EP fix does not justify adopting EP for this load.

Validation: r5 nofuse gate 195/200, original baseline 197/200 or 195/200 across source comparisons; actual gate/trace summary retained.

### Retained output and validation examples

- [001-summary.txt](content/items/artifacts/001-summary.txt)
- [002-gate-nofuse.out](content/items/artifacts/002-gate-nofuse.out)
- [003-check-nofuse.txt](content/items/artifacts/003-check-nofuse.txt)
- [004-nofuse-dp0.txt](content/items/artifacts/004-nofuse-dp0.txt)
- [005-gate-aggR.out](content/items/artifacts/005-gate-aggR.out)
- [006-bench-aggR-summary.json](content/items/artifacts/006-bench-aggR-summary.json)
- [007-aggR-dp0.txt](content/items/artifacts/007-aggR-dp0.txt)
- [010-window-base.json](content/items/artifacts/010-window-base.json)
- [011-window-agrs.json](content/items/artifacts/011-window-agrs.json)
- [012-window-agrs3.json](content/items/artifacts/012-window-agrs3.json)
- [013-window-agrs4.json](content/items/artifacts/013-window-agrs4.json)

## Reproduction

Hold DP4 and the MTP3 synthetic decode workload fixed. Compare r5 with the four repeated non-EP fusion controls and check the native output gates.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [glm-vllm-ep-shared-expert-row-localization/008-round.sh](../glm-vllm-ep-shared-expert-row-localization/content/items/artifacts/008-round.sh)
- [glm-vllm-agrs-full-capture/018-decode_window.py](../glm-vllm-agrs-full-capture/content/items/artifacts/018-decode_window.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `e n=200 errors=0 correct=194/200 (0.970) bad_start=0 gar; {"file": "${WIKI_PATH_001}", "n_req": 104, "window_s": 69.1, "window_start_s": 199.7, "excluded` | [001-summary.txt](content/items/artifacts/001-summary.txt) (line 1) |
| `WIKI_PATH_002` | `e n=200 errors=0 correct=195/200 (0.975) bad_start=0 gar; {"file": "${WIKI_PATH_002}", "n_req": 104, "window_s": 62.7, "window_start_s": 235.5, "excluded` | [001-summary.txt](content/items/artifacts/001-summary.txt) (line 2) |
| `WIKI_PATH_003` | `R=${R:-${WIKI_PATH_003}}` | [glm-vllm-ep-shared-expert-row-localization/008-round.sh](../glm-vllm-ep-shared-expert-row-localization/content/items/artifacts/008-round.sh) (line 9) |
| `WIKI_PATH_004` | `{"file": "${WIKI_PATH_004}", "n_req": 104, "window_s": 55.3, "window_start_s": 211.0, "excluded` | [012-window-agrs3.json](content/items/artifacts/012-window-agrs3.json) (line 1) |
| `WIKI_PATH_005` | `{"file": "${WIKI_PATH_005}", "n_req": 104, "window_s": 60.3, "window_start_s": 211.8, "excluded` | [013-window-agrs4.json](content/items/artifacts/013-window-agrs4.json) (line 1) |

## Limitations

The controls are historical and did not run on an identical GPU pair. Keep EP results separate.

No one isolated contemporaneous same-GPU pair for this knob; source baseline repeated and comparison scope component-only. Original test summaries, gate and trace-cat retained.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-summary.txt](content/items/artifacts/001-summary.txt)
- [002-gate-nofuse.out](content/items/artifacts/002-gate-nofuse.out)
- [003-check-nofuse.txt](content/items/artifacts/003-check-nofuse.txt)
- [004-nofuse-dp0.txt](content/items/artifacts/004-nofuse-dp0.txt)
- [005-gate-aggR.out](content/items/artifacts/005-gate-aggR.out)
- [006-bench-aggR-summary.json](content/items/artifacts/006-bench-aggR-summary.json)
- [007-aggR-dp0.txt](content/items/artifacts/007-aggR-dp0.txt)
- [glm-vllm-ep-shared-expert-row-localization/008-round.sh](../glm-vllm-ep-shared-expert-row-localization/content/items/artifacts/008-round.sh)
- [glm-vllm-agrs-full-capture/018-decode_window.py](../glm-vllm-agrs-full-capture/content/items/artifacts/018-decode_window.py)
- [010-window-base.json](content/items/artifacts/010-window-base.json)
- [011-window-agrs.json](content/items/artifacts/011-window-agrs.json)
- [012-window-agrs3.json](content/items/artifacts/012-window-agrs3.json)
- [013-window-agrs4.json](content/items/artifacts/013-window-agrs4.json)
