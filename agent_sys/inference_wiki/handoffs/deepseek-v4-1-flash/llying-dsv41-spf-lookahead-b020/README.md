# DeepSeek-V4.1 Flash spf lookahead b020

**Tags** `agent_sys_type:handoff` `attention:csa2` `attention:swa` `bottleneck:scheduling` `engine:vllm` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:e2e` `method:scheduling` `model:deepseek-v4-1-flash` `moe:routed` `scope:di` `stage:p` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original deepseek-v4-1-flash experiment collection by llying.

## Run and environment

DSv4.1 Flash, vLLM, MI355X. Preserve the original workload, graph/MTP mode, stage and measurement boundary.

Original run identities: `B/020 cr-020-k01-spfla-c896-1202T1105`, `B/040 baseline rerun`.

## Results

B/020 k01 661,359 tok/s/GPU, TTFT p50/p90 2.21/5.03 s versus B/040 658,755 tok/s/GPU, 2.43/9.73 s (p90 −48.3%).

Comparison: Same-node B/020 vs B/040. The Handoff covers the retained B-series comparison.

Validation: Separate k01 GATE reported GSM8K .975, needles all correct and lookahead known=128–228 (LOG lines 306). B/020 GATE=0 carried prior qualified configuration; actual run rc=0.

### Retained output and validation examples

- [001-compare.txt](content/items/artifacts/001-compare.txt)
- [004-steplog.txt](content/items/artifacts/004-steplog.txt)
- [005-summary.txt](content/items/artifacts/005-summary.txt)
- [007-compare.txt](content/items/artifacts/007-compare.txt)
- [010-steplog.txt](content/items/artifacts/010-steplog.txt)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [015-004-k01-gate.sh](content/items/artifacts/015-004-k01-gate.sh)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [013-c30-dmnbt-np.sh](content/items/artifacts/013-c30-dmnbt-np.sh)
- [014-k01-pspf-la.sh](content/items/artifacts/014-k01-pspf-la.sh)
- [015-004-k01-gate.sh](content/items/artifacts/015-004-k01-gate.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `source ${WIKI_PATH_001}` | [013-c30-dmnbt-np.sh](content/items/artifacts/013-c30-dmnbt-np.sh) (line 4) |
| `WIKI_PATH_002` | `source ${WIKI_PATH_002}` | [014-k01-pspf-la.sh](content/items/artifacts/014-k01-pspf-la.sh) (line 7) |
| `WIKI_PATH_003` | `source ${WIKI_PATH_003}` | [015-004-k01-gate.sh](content/items/artifacts/015-004-k01-gate.sh) (line 2) |

## Limitations

Historical paired latency summary projection, not independent replay of later A/050.

- Detailed A/050 raw directory and separate burst gate result file are absent; B/020 and B/040 original run summaries/compare/step metrics survive. Reconstruct B comparison only and retain A/050 as source-qualified corroboration.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-compare.txt](content/items/artifacts/001-compare.txt)
- [002-kfd-evictions.txt](content/items/artifacts/002-kfd-evictions.txt)
- [003-slow-steps.txt](content/items/artifacts/003-slow-steps.txt)
- [004-steplog.txt](content/items/artifacts/004-steplog.txt)
- [005-summary.txt](content/items/artifacts/005-summary.txt)
- [006-umbp-avail.txt](content/items/artifacts/006-umbp-avail.txt)
- [007-compare.txt](content/items/artifacts/007-compare.txt)
- [008-kfd-evictions.txt](content/items/artifacts/008-kfd-evictions.txt)
- [009-slow-steps.txt](content/items/artifacts/009-slow-steps.txt)
- [010-steplog.txt](content/items/artifacts/010-steplog.txt)
- [011-summary.txt](content/items/artifacts/011-summary.txt)
- [012-umbp-avail.txt](content/items/artifacts/012-umbp-avail.txt)
- [013-c30-dmnbt-np.sh](content/items/artifacts/013-c30-dmnbt-np.sh)
- [014-k01-pspf-la.sh](content/items/artifacts/014-k01-pspf-la.sh)
- [015-004-k01-gate.sh](content/items/artifacts/015-004-k01-gate.sh)
