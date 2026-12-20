# GLM-5.2 native quality error attribution

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:correctness` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `role:diagnostic` `scope:di` `stage:all`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 3 GLM-5.2 SGLang v0.5.22 qualified corrected PD production versus stock aggregated model controls, true/native correctness probes. Source compares same 1,319 questions, temperature0, max_tokens16384, concurrency64; reference precision/caching scopes explicit.

Original run identities: `B production 1319`, `stock MXFP4`, `stock FP8`, `stock MXFP4+FP8KV`, `stock repeat`.

## Results

Recounted actual 1,319-question native gate vectors: E10+fix 1274 correct/0 garbles; stock MXFP4 BF16 KV1284/0, stock FP8 BF16 KV1275/0, stock MXFP4 FP8 KV1273/0; stock MXFP4 BF16 second repeat1274/1 (reported false garble). Intersection of incorrect doc IDs across first four arms is 27. Raw correct flags differ slightly from source manual numeric normalization (e.g. `20.00` false negative); pairwise errors not all runtime faults. Actual same-prompt stock reference and repeated run quantify model/reduction variation, useful for milestone quality.

Comparison: Join by doc_id, compare raw correct/garbled/bad-start/cap, intersection of incorrect questions, pairwise discordant outcomes and repeated stock variation. Human/manual verification of flagged samples and numeric equivalence separates evaluation artifact. Do not infer byte-identical text requirement.

Validation: All five source gzip raw probe outputs present. Independent recount of correct counts and common wrong IDs performed. Source report adds manual numeric normalization and specific long-prefix controls. No optimization claim is attached; this is a successful analysis method and milestone-quality example.

### Retained output and validation examples

- [001-arm-B-prod-1103T1612.probe.jsonl.gz](content/items/artifacts/001-arm-B-prod-1103T1612.probe.jsonl.gz)
- [002-mxfp4-stock.probe.jsonl.gz](content/items/artifacts/002-mxfp4-stock.probe.jsonl.gz)
- [003-fp8-stock.probe.jsonl.gz](content/items/artifacts/003-fp8-stock.probe.jsonl.gz)
- [004-mxfp4-fp8kv.probe.jsonl.gz](content/items/artifacts/004-mxfp4-fp8kv.probe.jsonl.gz)
- [005-mxfp4-stock-r2.probe.jsonl.gz](content/items/artifacts/005-mxfp4-stock-r2.probe.jsonl.gz)
- [006-mxfp4-stock.longctx-1-16000.jsonl.gz](content/items/artifacts/006-mxfp4-stock.longctx-1-16000.jsonl.gz)
- [007-fp8-stock.longctx-1-16000.jsonl.gz](content/items/artifacts/007-fp8-stock.longctx-1-16000.jsonl.gz)
- [009-RESULT.zh-CN.md](content/items/artifacts/009-RESULT.zh-CN.md)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [008-ref_run.sh](content/items/artifacts/008-ref_run.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `PKG=${WIKI_PATH_001}` | [008-ref_run.sh](content/items/artifacts/008-ref_run.sh) (line 11) |
| `WIKI_PATH_002` | `OUT=${OUT:-${WIKI_PATH_002}}` | [008-ref_run.sh](content/items/artifacts/008-ref_run.sh) (line 12) |
| `WIKI_PATH_003` | `prompts="${PROBE_PROMPTS:-${WIKI_PATH_003}}"` | [008-ref_run.sh](content/items/artifacts/008-ref_run.sh) (line 21) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-arm-B-prod-1103T1612.probe.jsonl.gz](content/items/artifacts/001-arm-B-prod-1103T1612.probe.jsonl.gz)
- [002-mxfp4-stock.probe.jsonl.gz](content/items/artifacts/002-mxfp4-stock.probe.jsonl.gz)
- [003-fp8-stock.probe.jsonl.gz](content/items/artifacts/003-fp8-stock.probe.jsonl.gz)
- [004-mxfp4-fp8kv.probe.jsonl.gz](content/items/artifacts/004-mxfp4-fp8kv.probe.jsonl.gz)
- [005-mxfp4-stock-r2.probe.jsonl.gz](content/items/artifacts/005-mxfp4-stock-r2.probe.jsonl.gz)
- [006-mxfp4-stock.longctx-1-16000.jsonl.gz](content/items/artifacts/006-mxfp4-stock.longctx-1-16000.jsonl.gz)
- [007-fp8-stock.longctx-1-16000.jsonl.gz](content/items/artifacts/007-fp8-stock.longctx-1-16000.jsonl.gz)
- [008-ref_run.sh](content/items/artifacts/008-ref_run.sh)
- [009-RESULT.zh-CN.md](content/items/artifacts/009-RESULT.zh-CN.md)
- [010-README.zh-CN.md](content/items/artifacts/010-README.zh-CN.md)
- [011-README.zh-CN.md](content/items/artifacts/011-README.zh-CN.md)
