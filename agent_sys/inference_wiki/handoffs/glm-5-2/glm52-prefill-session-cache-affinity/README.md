# GLM-5.2 SGLang prefill session affinity and cache locality

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:cache` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `method:router` `model:glm-5-2` `moe:routed` `scope:di` `stage:p` `stage:router`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/queue-residence/README.md).

## Purpose

Check whether repeated sessions keep their prefill rank.

## Run and environment

September 28 historical GLM-5.2 SGLang TP8/DP8 two-node, MI355X; prefill-only session affinity on session-ID-aware AgentX. Independent functional/route smoke and later RB/B4 true native gate of combined recipe. The AgentX timing used simulated acceptance 3.61.

Original run identities: `session-affinity smoke both/prefill/off TTL tests`, `P-only formal C80`.

## Results

Session affinity implementation passed offline 285 unit +26 HTTP +4 integration +14 render probes and four live smoke modes (73 requests,69 P/D paired and four intentional disconnects). P-only formal run retained 490/490 repeated sessions on one P rank; matched 9,394 turns showed miss 5,636.8→4,730.8 tokens (−16.07%), mean TTFT 7.677→6.627s (−13.68%), P queue 2.745→2.065s (−24.78%). Original output score +2.15% within possible run noise, ITL worsened; use verified locality and queue reduction scope.

Comparison: Use same session key and role-specific binding; compare matched source trace turns and objective cache phases against G0. Source says old historical comparisons limited by time/node/cache composition; bound positive result to observed cache/TTFT mechanism and functional correctness.

Validation: Original offline-tests.txt and all four actual live smoke result JSONs, performance case-audit and session-affinity/matched-requests records persist. Tests verify assigned rank and bootstrap room, lease cleanup, TTL and inactive/active sessions, not just HTTP 200. Later native recipe 16-answer gate supports deployed role binding.

### Retained output and validation examples

- [002-prefill-3600-105085e0-result.json](content/items/artifacts/002-prefill-3600-105085e0-result.json)
- [003-both-3600-c376fd7d-result.json](content/items/artifacts/003-both-3600-c376fd7d-result.json)
- [004-both-2-293d1c42-result.json](content/items/artifacts/004-both-2-293d1c42-result.json)
- [005-off-3600-85730ada-result.json](content/items/artifacts/005-off-3600-85730ada-result.json)

## Reproduction

Exercise both-leg, prefill-only, off and expiry cases. Count intentional disconnects separately. Match the formal P-only sessions by ID and compare misses and P queue duration.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [010-analyze_sessions.py](content/items/artifacts/010-analyze_sessions.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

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

ITL worsened while cache locality improved. The output score difference is within possible run noise.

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
