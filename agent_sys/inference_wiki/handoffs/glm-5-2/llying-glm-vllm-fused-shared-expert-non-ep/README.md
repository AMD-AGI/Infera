# GLM-5.2 vLLM fused shared expert non ep

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:kernel` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:moe` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

GLM-5.2 vLLM v0.34 MI355X DP4 non-EP, MTP3 synthetic decode window, same source test series. Scope measured component step cost.

Original run identities: `A2-r5-nofuse`, `TrackA-stock-non-EP`.

## Results

Non-EP fusion-on baseline ~52.9 ms per decode step; non-EP shared-expert fusion off 55.33 ms (+2.4 ms). Source reports default baseline four runs 52.86–52.98 ms. EP path without fusion is a different, slower route and excluded.

Comparison: Non-EP fusion on versus off; separately validated source EP fix does not justify adopting EP for this load.

Validation: r5 nofuse gate195/200, original baseline197/200 or195/200 across source comparisons; actual gate/trace summary retained.

### Retained output and validation examples

- [001-summary.txt](content/items/artifacts/001-summary.txt)
- [002-gate-nofuse.out](content/items/artifacts/002-gate-nofuse.out)
- [003-check-nofuse.txt](content/items/artifacts/003-check-nofuse.txt)
- [004-nofuse-dp0.txt](content/items/artifacts/004-nofuse-dp0.txt)
- [005-gate-aggR.out](content/items/artifacts/005-gate-aggR.out)
- [006-bench-aggR-summary.json](content/items/artifacts/006-bench-aggR-summary.json)
- [007-aggR-dp0.txt](content/items/artifacts/007-aggR-dp0.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [008-round.sh](content/items/artifacts/008-round.sh)
- [009-decode_window.py](content/items/artifacts/009-decode_window.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `e n=200 errors=0 correct=194/200 (0.970) bad_start=0 gar; {"file": "${WIKI_PATH_001}", "n_req": 104, "window_s": 69.1, "window_start_s": 199.7, "excluded_s` | [001-summary.txt](content/items/artifacts/001-summary.txt) (line 1) |
| `WIKI_PATH_002` | `e n=200 errors=0 correct=195/200 (0.975) bad_start=0 gar; {"file": "${WIKI_PATH_002}", "n_req": 104, "window_s": 62.7, "window_start_s": 235.5, "excluded_s` | [001-summary.txt](content/items/artifacts/001-summary.txt) (line 2) |
| `WIKI_PATH_003` | `R=${R:-${WIKI_PATH_003}}` | [008-round.sh](content/items/artifacts/008-round.sh) (line 9) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

- No one isolated contemporaneous same-GPU pair for this knob; source baseline repeated and comparison scope component-only. Original test summaries, gate and trace-cat retained.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
- [008-round.sh](content/items/artifacts/008-round.sh)
- [009-decode_window.py](content/items/artifacts/009-decode_window.py)
