# GLM-5.2 SGLang PP8 prefill and TP8 decode C208 serving reference

**Tags** `agent_sys_type:handoff` `attention:dsa` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `method:dpa` `method:pp` `method:tp` `model:glm-5-2` `moe:routed` `scope:di` `stage:all`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Reproduce the PP8/TP8 C208 serving reference.

## Run and environment

November 5–6 and 16 SGLang GLM-5.2 v0.5.22, 8×PP prefill and TP8/DPA8 decode across two MI355X nodes, C208 3600s scoring with K3 SIM 2.99 and separately verified native outputs.

Original run identities: `arm-C-1p1d-pp8-1105T2333`, `37-opt-pp8-score`, `11-16 P8D8 repeat`.

## Results

Qualified 1P(PP8)+1D(TP8/DP8) 16-GPU C208 historical reference, score 56,593 total tok/s/GPU, output 428.9, 5.036 req/s, 18,265 completed /47 boundary dropped, intvty p90 70.9, TTFT p90 14.47s, native gate probe 197/200 zero garbled. P queue present in 92% windows, fresh compute 20,453 tok/s. Independent reproduction 54,468 across cluster with gate 195/200, long context pass and true acceptance 3.62, showing actual P/D shape and node sensitivity.

Comparison: Use qualified final recipe as a reference and compare separately to other P/D shapes or cluster under controlled conditions. Existing source 1PP8 vs 2PP4 +4.6% is cross-node and noise later up to 6%; retain absolute validated operating point without claiming isolated topology gain.

Validation: Original PP8 gate gzip independently counted 197/200 and no garbles, original score-pp8.txt and config/launch scripts retained. Later reproduction source details native gate and complete processed result. Valid run supports reproducibility and measured bottleneck context.

### Retained output and validation examples

- [002-36-opt-pp8-gate.sh](content/items/artifacts/002-36-opt-pp8-gate.sh)
- [003-37-opt-pp8-score.sh](content/items/artifacts/003-37-opt-pp8-score.sh)
- [004-arm-C-1p1d-pp8-1105T2333.probe.jsonl.gz](content/items/artifacts/004-arm-C-1p1d-pp8-1105T2333.probe.jsonl.gz)
- [005-arm-C-1p1d-pp8-1105T2333.longctx-1-16000.jsonl.gz](content/items/artifacts/005-arm-C-1p1d-pp8-1105T2333.longctx-1-16000.jsonl.gz)
- [006-score-pp8.txt](content/items/artifacts/006-score-pp8.txt)
- [008-score-p8d8-gemfix-c208.txt](content/items/artifacts/008-score-p8d8-gemfix-c208.txt)
- [009-pp8-prefill-stages.txt](content/items/artifacts/009-pp8-prefill-stages.txt)
- [012-RESULT.md](content/items/artifacts/012-RESULT.md)

In 012-RESULT.md, source lines 335–337 are the pre-run proposal (PP8 untested, expected −3% to +5%), not a result. Lines 484–492 record the measured C208 result and the PP8 native gate (smoke 6/6, probe 0.985, 16k 32/32 + 31/32, acceptance length 3.60). Line 37 of 013-README.md records the reproduction's gate.

## Reproduction

Match 16 GPUs and the recorded PP8 and DPA8 roles. Recount the 3,600-second score, boundary drops and native probe. Keep the second allocation’s run separate.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-arm-C-1p1d-pp8.env](content/items/artifacts/001-arm-C-1p1d-pp8.env)
- [002-36-opt-pp8-gate.sh](content/items/artifacts/002-36-opt-pp8-gate.sh)
- [003-37-opt-pp8-score.sh](content/items/artifacts/003-37-opt-pp8-score.sh)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `PROBE_N=200 LONGCTX_SPECS="16000:64" EVAL=0 exec bash ${WIKI_PATH_001} pp8-gate 50 gate arm-C-1p1d-pp8.env` | [002-36-opt-pp8-gate.sh](content/items/artifacts/002-36-opt-pp8-gate.sh) (line 3) |
| `WIKI_PATH_002` | `o=${WIKI_PATH_002}` | [003-37-opt-pp8-score.sh](content/items/artifacts/003-37-opt-pp8-score.sh) (line 3) |
| `WIKI_PATH_003` | `== run=${WIKI_PATH_003} window 2026-11-06 22:27:05 .. 2026-11-06 23:27:05` | [006-score-pp8.txt](content/items/artifacts/006-score-pp8.txt) (line 1) |
| `WIKI_PATH_004` | `== run=${WIKI_PATH_004} window 2026-11-16 11:34:27 .. 2026-11-16 12:34:27` | [008-score-p8d8-gemfix-c208.txt](content/items/artifacts/008-score-p8d8-gemfix-c208.txt) (line 1) |

## Limitations

The two measured deployments differed in node and placement. Their range is a reference for the whole stack.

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
- [glm52-kernel-cost-roofline-review/013-WEEKLY-20261103-20261110.md](../glm52-kernel-cost-roofline-review/content/items/artifacts/013-WEEKLY-20261103-20261110.md)
- [011-KERNEL-PROGRESS-20261109.md](content/items/artifacts/011-KERNEL-PROGRESS-20261109.md)
- [012-RESULT.md](content/items/artifacts/012-RESULT.md)
- [013-README.md](content/items/artifacts/013-README.md)
