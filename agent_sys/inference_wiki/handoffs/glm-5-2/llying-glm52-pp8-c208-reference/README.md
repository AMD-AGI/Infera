# GLM-5.2 pp8 c208 reference

**Tags** `agent_sys_type:handoff` `attention:dsa` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `method:dpa` `method:pp` `method:tp` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:all`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 5–6 and 16 SGLang GLM-5.2 v0.5.22, 8×PP prefill and TP8/DPA8 decode across two MI355X nodes, C208 3600s scoring with K3 SIM 2.99 and separately verified native outputs.

Original run identities: `arm-C-1p1d-pp8-1105T2333`, `37-opt-pp8-score`, `11-16 P8D8 repeat`.

## Results

Qualified 1P(PP8)+1D(TP8/DP8) 16-GPU C208 historical reference, score56,593 total tok/s/GPU, output428.9, 5.036 req/s, 18,265 completed /47 boundary dropped, intvty p90 70.9, TTFT p90 14.47s, native gate probe197/200 zero garbled. P queue present in92% windows, fresh compute20,453 tok/s. Independent reproduction 54,468 across cluster with gate195/200, long context pass and true acceptance3.62, showing actual P/D shape and node sensitivity.

Comparison: Use qualified final recipe as a reference and compare separately to other P/D shapes or cluster under controlled conditions. Existing source 1PP8 vs 2PP4 +4.6% is cross-node and noise later up to6%; retain absolute validated operating point without claiming isolated topology gain.

Validation: Original PP8 gate gzip independently counted197/200 and no garbles, original score-pp8.txt and config/launch scripts retained. Later reproduction source details native gate and complete processed result. Valid run supports reproducibility and measured bottleneck context.

### Retained output and validation examples

- [002-36-opt-pp8-gate.sh](content/items/artifacts/002-36-opt-pp8-gate.sh)
- [003-37-opt-pp8-score.sh](content/items/artifacts/003-37-opt-pp8-score.sh)
- [004-arm-C-1p1d-pp8-1105T2333.probe.jsonl.gz](content/items/artifacts/004-arm-C-1p1d-pp8-1105T2333.probe.jsonl.gz)
- [005-arm-C-1p1d-pp8-1105T2333.longctx-1-16000.jsonl.gz](content/items/artifacts/005-arm-C-1p1d-pp8-1105T2333.longctx-1-16000.jsonl.gz)
- [006-score-pp8.txt](content/items/artifacts/006-score-pp8.txt)
- [008-score-p8d8-gemfix-c208.txt](content/items/artifacts/008-score-p8d8-gemfix-c208.txt)
- [009-pp8-prefill-stages.txt](content/items/artifacts/009-pp8-prefill-stages.txt)
- [012-RESULT.zh-CN.md](content/items/artifacts/012-RESULT.zh-CN.md)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-arm-C-1p1d-pp8.env](content/items/artifacts/001-arm-C-1p1d-pp8.env)
- [002-36-opt-pp8-gate.sh](content/items/artifacts/002-36-opt-pp8-gate.sh)
- [003-37-opt-pp8-score.sh](content/items/artifacts/003-37-opt-pp8-score.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `PROBE_N=200 LONGCTX_SPECS="16000:64" EVAL=0 exec bash ${WIKI_PATH_001} pp8-gate 50 gate arm-C-1p1d-pp8.env` | [002-36-opt-pp8-gate.sh](content/items/artifacts/002-36-opt-pp8-gate.sh) (line 3) |
| `WIKI_PATH_002` | `o=${WIKI_PATH_002}` | [003-37-opt-pp8-score.sh](content/items/artifacts/003-37-opt-pp8-score.sh) (line 3) |
| `WIKI_PATH_003` | `== run=${WIKI_PATH_003} window 2026-11-06 22:27:05 .. 2026-11-06 23:27:05` | [006-score-pp8.txt](content/items/artifacts/006-score-pp8.txt) (line 1) |
| `WIKI_PATH_004` | `== run=${WIKI_PATH_004} window 2026-11-16 11:34:27 .. 2026-11-16 12:34:27` | [008-score-p8d8-gemfix-c208.txt](content/items/artifacts/008-score-p8d8-gemfix-c208.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-arm-C-1p1d-pp8.env](content/items/artifacts/001-arm-C-1p1d-pp8.env)
- [002-36-opt-pp8-gate.sh](content/items/artifacts/002-36-opt-pp8-gate.sh)
- [003-37-opt-pp8-score.sh](content/items/artifacts/003-37-opt-pp8-score.sh)
- [004-arm-C-1p1d-pp8-1105T2333.probe.jsonl.gz](content/items/artifacts/004-arm-C-1p1d-pp8-1105T2333.probe.jsonl.gz)
- [005-arm-C-1p1d-pp8-1105T2333.longctx-1-16000.jsonl.gz](content/items/artifacts/005-arm-C-1p1d-pp8-1105T2333.longctx-1-16000.jsonl.gz)
- [006-score-pp8.txt](content/items/artifacts/006-score-pp8.txt)
- [008-score-p8d8-gemfix-c208.txt](content/items/artifacts/008-score-p8d8-gemfix-c208.txt)
- [009-pp8-prefill-stages.txt](content/items/artifacts/009-pp8-prefill-stages.txt)
- [010-WEEKLY-20261103-20261110.md](content/items/artifacts/010-WEEKLY-20261103-20261110.md)
- [011-KERNEL-PROGRESS-20261109.zh-CN.md](content/items/artifacts/011-KERNEL-PROGRESS-20261109.zh-CN.md)
- [012-RESULT.zh-CN.md](content/items/artifacts/012-RESULT.zh-CN.md)
- [013-README.zh-CN.md](content/items/artifacts/013-README.zh-CN.md)
