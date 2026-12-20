# GLM-5.2 prefill session cache affinity

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:cache` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:router` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:p` `stage:router`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

September 28 historical GLM-5.2 SGLang TP8/DP8 two-node, MI355X; prefill-only session affinity on session-ID-aware AgentX. Independent functional/route smoke and later RB/B4 true native gate of combined recipe.

Original run identities: `session-affinity smoke both/prefill/off TTL tests`, `P-only formal C80`.

## Results

Session affinity implementation passed offline 285 unit +26 HTTP +4 integration +14 render probes and four live smoke modes (73 requests,69 P/D paired and four intentional disconnects). P-only formal run retained 490/490 repeated sessions on one P rank; matched 9,394 turns showed miss 5,636.8→4,730.8 tokens (−16.07%), mean TTFT7.677→6.627s (−13.68%), P queue2.745→2.065s (−24.78%). Original output score +2.15% within possible run noise, ITL worsened; use verified locality and queue reduction scope.

Comparison: Use same session key and role-specific binding; compare matched source trace turns and objective cache phases against G0. Source says old historical comparisons limited by time/node/cache composition; bound positive result to observed cache/TTFT mechanism and functional correctness.

Validation: Original offline-tests.txt and all four actual live smoke result JSONs, performance case-audit and session-affinity/matched-requests records persist. Tests verify assigned rank and bootstrap room, lease cleanup, TTL and inactive/active sessions, not just HTTP200. Later native recipe 16-answer gate supports deployed role binding.

### Retained output and validation examples

- [002-prefill-3600-105085e0-result.json](content/items/artifacts/002-prefill-3600-105085e0-result.json)
- [003-both-3600-c376fd7d-result.json](content/items/artifacts/003-both-3600-c376fd7d-result.json)
- [004-both-2-293d1c42-result.json](content/items/artifacts/004-both-2-293d1c42-result.json)
- [005-off-3600-85730ada-result.json](content/items/artifacts/005-off-3600-85730ada-result.json)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [010-analyze_sessions.py](content/items/artifacts/010-analyze_sessions.py)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `Compiling infera-router v0.1.0 (${WIKI_PATH_001})` | [001-offline-tests.txt](content/items/artifacts/001-offline-tests.txt) (line 1) |
| `WIKI_PATH_002` | `Running unittests src/lib.rs (${WIKI_PATH_002})` | [001-offline-tests.txt](content/items/artifacts/001-offline-tests.txt) (line 3) |
| `WIKI_PATH_003` | `Running unittests src/main.rs (${WIKI_PATH_003})` | [001-offline-tests.txt](content/items/artifacts/001-offline-tests.txt) (line 294) |
| `WIKI_PATH_004` | `Running tests/functional.rs (${WIKI_PATH_004})` | [001-offline-tests.txt](content/items/artifacts/001-offline-tests.txt) (line 300) |
| `WIKI_PATH_005` | `Running tests/kv_event_nats.rs (${WIKI_PATH_005})` | [001-offline-tests.txt](content/items/artifacts/001-offline-tests.txt) (line 332) |
| `WIKI_PATH_006` | `Running tests/kv_event_zmq.rs (${WIKI_PATH_006})` | [001-offline-tests.txt](content/items/artifacts/001-offline-tests.txt) (line 342) |
| `WIKI_PATH_007` | `Running tests/render_probe.rs (${WIKI_PATH_007})` | [001-offline-tests.txt](content/items/artifacts/001-offline-tests.txt) (line 352) |
| `WIKI_PATH_008` | `"reference": "${WIKI_PATH_008}",` | [007-matched-requests.json](content/items/artifacts/007-matched-requests.json) (line 2) |
| `WIKI_PATH_009` | `"candidate": "${WIKI_PATH_009}",` | [007-matched-requests.json](content/items/artifacts/007-matched-requests.json) (line 3) |
| `WIKI_PATH_010` | `"model": "${WIKI_PATH_010}",` | [009-agentx_conc80.json](content/items/artifacts/009-agentx_conc80.json) (line 6) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-offline-tests.txt](content/items/artifacts/001-offline-tests.txt)
- [002-prefill-3600-105085e0-result.json](content/items/artifacts/002-prefill-3600-105085e0-result.json)
- [003-both-3600-c376fd7d-result.json](content/items/artifacts/003-both-3600-c376fd7d-result.json)
- [004-both-2-293d1c42-result.json](content/items/artifacts/004-both-2-293d1c42-result.json)
- [005-off-3600-85730ada-result.json](content/items/artifacts/005-off-3600-85730ada-result.json)
- [006-session-affinity.json](content/items/artifacts/006-session-affinity.json)
- [007-matched-requests.json](content/items/artifacts/007-matched-requests.json)
- [008-case-audit.json](content/items/artifacts/008-case-audit.json)
- [009-agentx_conc80.json](content/items/artifacts/009-agentx_conc80.json)
- [010-analyze_sessions.py](content/items/artifacts/010-analyze_sessions.py)
