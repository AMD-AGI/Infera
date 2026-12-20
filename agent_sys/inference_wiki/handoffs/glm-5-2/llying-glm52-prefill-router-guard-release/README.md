# GLM-5.2 prefill router guard release

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:load-balance` `bottleneck:scheduling` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:router` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:p` `stage:router`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

September 23 GLM-5.2 P8D8 historical SGLang, C80 4K chunk, same engine processes and router binary, guard mode as only changed variable. Original simulated acceptance experiment; original run audit validated protocol and later accepted RB/B4 recipes with R1 have independent true-answer gates.

Original run identities: `A0`, `G0`, `R1 guard lifecycle`.

## Results

A0 versus G0 same engines and same node pair: P guard release on P response body completion instead of final D completion reduced selected P active_blocks mean 13,046→3,201, all 10,934 observed release records separated=true. P queue mean4.857→2.677s, TTFT9.860→7.579s. Source timing-only score20,166→21,264 tok/s/GPU (+5.44%) and output161.66→168.70, matched9,091 trace turns with queue−43.78%, TTFT−22.63%. Source says one same-pair full comparison, rollback verification preempted; later P-bound versus D-bound portability differs.

Comparison: A0 P accounting released on client D end versus G0 P HTTP drain completion, reset caches, same 884 warmup requests and 3600-second profile. Compare actual guard lifecycle and selected-rank recorded work, matched requests, P waiting and D pressure.

Validation: Actual G0 case-validation and case-audit both passed, no formal export errors; guard-lifecycle-summary records 10934/10934 separated. Source later native RB/B4 16/16 gate validates a deployment including R1. Do not infer output-quality proof directly from simulated G0. Scope is verified router accounting effect and measured P queue under original timing contract.

### Retained output and validation examples

- [003-guard-lifecycle-summary.json](content/items/artifacts/003-guard-lifecycle-summary.json)
- [009-placement-answer-probe.json](content/items/artifacts/009-placement-answer-probe.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-router-prefill-guard.patch](content/items/artifacts/001-router-prefill-guard.patch)
- [002-analyze_guard_lifecycle.py](content/items/artifacts/002-analyze_guard_lifecycle.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"baseline": "${WIKI_PATH_001}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 2) |
| `WIKI_PATH_002` | `"model_path": "${WIKI_PATH_002}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 9) |
| `WIKI_PATH_003` | `"ResolvConfPath": "${WIKI_PATH_003}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10137) |
| `WIKI_PATH_004` | `"HostnamePath": "${WIKI_PATH_004}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10138) |
| `WIKI_PATH_005` | `"HostsPath": "${WIKI_PATH_005}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10139) |
| `WIKI_PATH_006` | `"LogPath": "${WIKI_PATH_006}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10140) |
| `WIKI_PATH_007` | `"${WIKI_PATH_007}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10152) |
| `WIKI_PATH_008` | `"${WIKI_PATH_008}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10153) |
| `WIKI_PATH_009` | `"${WIKI_PATH_009}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10154) |
| `WIKI_PATH_010` | `"${WIKI_PATH_010}"` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10155) |
| `WIKI_PATH_011` | `"LowerDir": "${WIKI_PATH_011}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10291) |
| `WIKI_PATH_012` | `"MergedDir": "${WIKI_PATH_012}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10292) |
| `WIKI_PATH_013` | `"UpperDir": "${WIKI_PATH_013}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10293) |
| `WIKI_PATH_014` | `"WorkDir": "${WIKI_PATH_014}"` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10294) |
| `WIKI_PATH_015` | `"Source": "${WIKI_PATH_015}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10301) |
| `WIKI_PATH_016` | `"Source": "${WIKI_PATH_016}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10325) |
| `WIKI_PATH_017` | `"Source": "${WIKI_PATH_017}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 10333) |
| `WIKI_PATH_018` | `"ResolvConfPath": "${WIKI_PATH_018}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 20978) |
| `WIKI_PATH_019` | `"HostnamePath": "${WIKI_PATH_019}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 20979) |
| `WIKI_PATH_020` | `"HostsPath": "${WIKI_PATH_020}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 20980) |
| `WIKI_PATH_021` | `"LogPath": "${WIKI_PATH_021}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 20981) |
| `WIKI_PATH_022` | `"${WIKI_PATH_022}"` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 20996) |
| `WIKI_PATH_023` | `"LowerDir": "${WIKI_PATH_023}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 21132) |
| `WIKI_PATH_024` | `"MergedDir": "${WIKI_PATH_024}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 21133) |
| `WIKI_PATH_025` | `"UpperDir": "${WIKI_PATH_025}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 21134) |
| `WIKI_PATH_026` | `"WorkDir": "${WIKI_PATH_026}"` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 21135) |
| `WIKI_PATH_027` | `"Source": "${WIKI_PATH_027}",` | [004-case-validation.json](content/items/artifacts/004-case-validation.json) (line 21174) |
| `WIKI_PATH_028` | `"run": "${WIKI_PATH_028}",` | [007-comparison.json](content/items/artifacts/007-comparison.json) (line 4) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-router-prefill-guard.patch](content/items/artifacts/001-router-prefill-guard.patch)
- [002-analyze_guard_lifecycle.py](content/items/artifacts/002-analyze_guard_lifecycle.py)
- [003-guard-lifecycle-summary.json](content/items/artifacts/003-guard-lifecycle-summary.json)
- [004-case-validation.json](content/items/artifacts/004-case-validation.json)
- [005-case-audit.json](content/items/artifacts/005-case-audit.json)
- [006-agentx_conc80.json](content/items/artifacts/006-agentx_conc80.json)
- [007-comparison.json](content/items/artifacts/007-comparison.json)
- [008-matched-requests.json](content/items/artifacts/008-matched-requests.json)
- [009-placement-answer-probe.json](content/items/artifacts/009-placement-answer-probe.json)
