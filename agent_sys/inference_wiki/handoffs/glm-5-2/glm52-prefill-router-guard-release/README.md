# GLM-5.2 SGLang prefill router guard release timing

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:load-balance` `bottleneck:scheduling` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `method:router` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `stage:router`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Verify when prefill router reservations are released.

## Run and environment

September 23 GLM-5.2 P8D8 historical SGLang, C80 4K chunk, same engine processes and router binary, guard mode as only changed variable. Original simulated acceptance experiment; original run audit validated protocol and later accepted RB/B4 recipes with R1 have independent true-answer gates. The AgentX timing used simulated acceptance 3.61.

Original run identities: `A0`, `G0`, `R1 guard lifecycle`.

## Results

A0 versus G0 same engines and same node pair: P guard release on P response body completion instead of final D completion reduced selected P active_blocks mean 13,046→3,201, all 10,934 observed release records separated=true. P queue mean 4.857→2.677s, TTFT 9.860→7.579s. Source timing-only score 20,166→21,264 tok/s/GPU (+5.44%) and output 161.66→168.70, matched 9,091 trace turns with queue −43.78%, TTFT −22.63%. Source says one same-pair full comparison, rollback verification preempted; later P-bound versus D-bound portability differs.

Comparison: A0 P accounting released on client D end versus G0 P HTTP drain completion, reset caches, same 884 warmup requests and 3600-second profile. Compare actual guard lifecycle and selected-rank recorded work, matched requests, P waiting and D pressure.

Validation: Actual G0 case-validation and case-audit both passed, no formal export errors; guard-lifecycle-summary records 10934/10934 separated. Source later native RB/B4 16/16 gate validates a deployment including R1. Do not infer output-quality proof directly from simulated G0. Scope is verified router accounting effect and measured P queue under original timing contract.

### Retained output and validation examples

- [003-guard-lifecycle-summary.json](content/items/artifacts/003-guard-lifecycle-summary.json)
- [009-placement-answer-probe.json](content/items/artifacts/009-placement-answer-probe.json)

## Reproduction

Use `gzip -dc` to inspect compressed payloads. Line numbers refer to the decompressed text.

Hold both engines fixed. Reset caches, replay the same 884 warmup requests, then compare A0 and G0 release events and selected-rank work. Reconcile all 10,934 separated releases.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-router-prefill-guard.patch](content/items/artifacts/001-router-prefill-guard.patch)
- [002-analyze_guard_lifecycle.py](content/items/artifacts/002-analyze_guard_lifecycle.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `"baseline": "${WIKI_PATH_001}",` | [007-comparison.json](content/items/artifacts/007-comparison.json) (line 3) |
| `WIKI_PATH_002` | `"model": "${WIKI_PATH_002}",` | [006-agentx_conc80.json](content/items/artifacts/006-agentx_conc80.json) (line 6) |
| `WIKI_PATH_028` | `"run": "${WIKI_PATH_028}",` | [007-comparison.json](content/items/artifacts/007-comparison.json) (line 4) |

## Limitations

The rollback was preempted. A later combined-recipe native gate cannot be counted as a standalone G0 quality rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-router-prefill-guard.patch](content/items/artifacts/001-router-prefill-guard.patch)
- [002-analyze_guard_lifecycle.py](content/items/artifacts/002-analyze_guard_lifecycle.py)
- [003-guard-lifecycle-summary.json](content/items/artifacts/003-guard-lifecycle-summary.json)
- [004-case-validation.json.gz](content/items/artifacts/004-case-validation.json.gz)
- [005-case-audit.json](content/items/artifacts/005-case-audit.json)
- [006-agentx_conc80.json](content/items/artifacts/006-agentx_conc80.json)
- [007-comparison.json](content/items/artifacts/007-comparison.json)
- [008-matched-requests.json](content/items/artifacts/008-matched-requests.json)
- [009-placement-answer-probe.json](content/items/artifacts/009-placement-answer-probe.json)
