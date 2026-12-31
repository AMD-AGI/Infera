# GLM-5.2 SGLang native GSM8K error attribution against stock controls

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:correctness` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:aggregated` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:aggregated` `scope:di` `stage:all`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Recount native quality and separate shared model errors from runtime-specific ones.

## Run and environment

November 3 GLM-5.2 SGLang v0.5.22 qualified corrected PD production versus stock aggregated model controls, true/native correctness probes. Source compares same 1,319 questions, temperature 0, max_tokens 16384, concurrency 64; reference precision/caching scopes explicit.

Original run identities: `B production 1319`, `stock MXFP4`, `stock FP8`, `stock MXFP4+FP8KV`, `stock repeat`.

## Results

Recounted actual 1,319-question native gate vectors: E10+fix 1274 correct/0 garbles; stock MXFP4 BF16 KV 1284/0, stock FP8 BF16 KV 1275/0, stock MXFP4 FP8 KV 1273/0; stock MXFP4 BF16 second repeat 1274/1 (reported false garble). Intersection of incorrect doc IDs across first four arms is 27. Raw correct flags differ slightly from source manual numeric normalization (e.g. `20.00` false negative); pairwise errors not all runtime faults. Actual same-prompt stock reference and repeated run quantify model/reduction variation, useful for milestone quality.

Comparison: Join by doc_id, compare raw correct/garbled/bad-start/cap, intersection of incorrect questions, pairwise discordant outcomes and repeated stock variation. Human/manual verification of flagged samples and numeric equivalence separates evaluation artifact. Do not infer byte-identical text requirement.

Validation: All five source gzip raw probe outputs present. Independent recount of correct counts and common wrong IDs performed. Source report adds manual numeric normalization and specific long-prefix controls. No optimization claim is attached; this is a successful analysis method and milestone-quality example.

### Retained output and validation examples

- [glm52-dp-graph-bound-consistency/016-arm-B-prod-1103T1612.probe.jsonl.gz](../glm52-dp-graph-bound-consistency/content/items/artifacts/016-arm-B-prod-1103T1612.probe.jsonl.gz)
- [002-mxfp4-stock.probe.jsonl.gz](content/items/artifacts/002-mxfp4-stock.probe.jsonl.gz)
- [003-fp8-stock.probe.jsonl.gz](content/items/artifacts/003-fp8-stock.probe.jsonl.gz)
- [004-mxfp4-fp8kv.probe.jsonl.gz](content/items/artifacts/004-mxfp4-fp8kv.probe.jsonl.gz)
- [005-mxfp4-stock-r2.probe.jsonl.gz](content/items/artifacts/005-mxfp4-stock-r2.probe.jsonl.gz)
- [006-mxfp4-stock.longctx-1-16000.jsonl.gz](content/items/artifacts/006-mxfp4-stock.longctx-1-16000.jsonl.gz)
- [007-fp8-stock.longctx-1-16000.jsonl.gz](content/items/artifacts/007-fp8-stock.longctx-1-16000.jsonl.gz)
- [009-RESULT.md](content/items/artifacts/009-RESULT.md)

## Reproduction

Join the first four 1,319-row probe files by numeric doc_id. Count correct and garbled flags per arm, intersect incorrect IDs and compare the fifth repeated stock run independently.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [008-ref_run.sh](content/items/artifacts/008-ref_run.sh)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `PKG=${WIKI_PATH_001}` | [008-ref_run.sh](content/items/artifacts/008-ref_run.sh) (line 11) |
| `WIKI_PATH_002` | `OUT=${OUT:-${WIKI_PATH_002}}` | [008-ref_run.sh](content/items/artifacts/008-ref_run.sh) (line 12) |
| `WIKI_PATH_003` | `prompts="${PROBE_PROMPTS:-${WIKI_PATH_003}}"` | [008-ref_run.sh](content/items/artifacts/008-ref_run.sh) (line 21) |

## Limitations

The original flags include numeric-format false negatives. Recount the stored booleans before applying any manual normalization.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [glm52-dp-graph-bound-consistency/016-arm-B-prod-1103T1612.probe.jsonl.gz](../glm52-dp-graph-bound-consistency/content/items/artifacts/016-arm-B-prod-1103T1612.probe.jsonl.gz)
- [002-mxfp4-stock.probe.jsonl.gz](content/items/artifacts/002-mxfp4-stock.probe.jsonl.gz)
- [003-fp8-stock.probe.jsonl.gz](content/items/artifacts/003-fp8-stock.probe.jsonl.gz)
- [004-mxfp4-fp8kv.probe.jsonl.gz](content/items/artifacts/004-mxfp4-fp8kv.probe.jsonl.gz)
- [005-mxfp4-stock-r2.probe.jsonl.gz](content/items/artifacts/005-mxfp4-stock-r2.probe.jsonl.gz)
- [006-mxfp4-stock.longctx-1-16000.jsonl.gz](content/items/artifacts/006-mxfp4-stock.longctx-1-16000.jsonl.gz)
- [007-fp8-stock.longctx-1-16000.jsonl.gz](content/items/artifacts/007-fp8-stock.longctx-1-16000.jsonl.gz)
- [008-ref_run.sh](content/items/artifacts/008-ref_run.sh)
- [009-RESULT.md](content/items/artifacts/009-RESULT.md)
- [010-README.md](content/items/artifacts/010-README.md)
- [011-README.md](content/items/artifacts/011-README.md)
