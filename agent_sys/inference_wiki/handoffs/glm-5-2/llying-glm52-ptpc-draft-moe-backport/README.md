# GLM-5.2 ptpc draft moe backport

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:moe` `main_propose:e2e` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 4 SGLang v0.5.22 GLM-5.2 MXFP4 two-node 4+4 C104 production variant, target precision unchanged, draft PTPC FP8 path.

Original run identities: `arm-C-prod-ptpcfix-1104T0334`, `32h-opt-Cptpcfix`.

## Results

Backporting #45800 restored real acceptance from about 1.2 with the broken PTPC path to 3.60 (PTPC-off 3.61). The retained 200-question probe recount is 198 correct and zero garbles. C104 score reported 53,666 versus 52,830 PTPC-off (+1.6%, single-run, near noise), and decode KV pool +1.6%. Only validated acceptance and draft precision compatibility are asserted.

Comparison: Same production stack with broken PTPC, PTPC disabled, and compatible glm4_moe.py backport. Independent raw gate and source-reported true acceptance; 3600 s scoring used SIM 2.99.

Validation: arm-C-prod-ptpcfix-1104T0334.probe.jsonl.gz was independently read: 198/200 correct, zero garbled. Source records 16K needle 32/32, long-prefix 30/32, true acceptance 3.60. Exact backport and arm config persist.

### Retained output and validation examples

- [006-arm-C-prod-ptpcfix-1104T0334.probe.jsonl.gz](content/items/artifacts/006-arm-C-prod-ptpcfix-1104T0334.probe.jsonl.gz)
- [007-arm-C-prod-ptpcfix-1104T0334.longctx-1-16000.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-1104T0334.longctx-1-16000.jsonl.gz)
- [008-score-Cptpcfix.txt](content/items/artifacts/008-score-Cptpcfix.txt)
- [009-arm-C-prod-ptpc0-1104T0134.probe.jsonl.gz](content/items/artifacts/009-arm-C-prod-ptpc0-1104T0134.probe.jsonl.gz)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-pr45800.diff](content/items/artifacts/001-pr45800.diff)
- [002-glm4_moe.pr45800.diff](content/items/artifacts/002-glm4_moe.pr45800.diff)
- [003-arm-C-prod-ptpcfix.env](content/items/artifacts/003-arm-C-prod-ptpcfix.env)
- [004-32g-acc-ptpcfix.sh](content/items/artifacts/004-32g-acc-ptpcfix.sh)
- [005-32h-opt-Cptpcfix.sh](content/items/artifacts/005-32h-opt-Cptpcfix.sh)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `PROBE_N=200 LONGCTX_SPECS="16000:64" EVAL=0 exec bash ${WIKI_PATH_001} acc-ptpcfix 30 gate arm-C-prod-ptpcfix.env` | [004-32g-acc-ptpcfix.sh](content/items/artifacts/004-32g-acc-ptpcfix.sh) (line 3) |
| `WIKI_PATH_002` | `o=${WIKI_PATH_002}` | [005-32h-opt-Cptpcfix.sh](content/items/artifacts/005-32h-opt-Cptpcfix.sh) (line 3) |
| `WIKI_PATH_003` | `== run=${WIKI_PATH_003} window 2026-11-04 04:06:37 .. 2026-11-04 05:06:37` | [008-score-Cptpcfix.txt](content/items/artifacts/008-score-Cptpcfix.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-pr45800.diff](content/items/artifacts/001-pr45800.diff)
- [002-glm4_moe.pr45800.diff](content/items/artifacts/002-glm4_moe.pr45800.diff)
- [003-arm-C-prod-ptpcfix.env](content/items/artifacts/003-arm-C-prod-ptpcfix.env)
- [004-32g-acc-ptpcfix.sh](content/items/artifacts/004-32g-acc-ptpcfix.sh)
- [005-32h-opt-Cptpcfix.sh](content/items/artifacts/005-32h-opt-Cptpcfix.sh)
- [006-arm-C-prod-ptpcfix-1104T0334.probe.jsonl.gz](content/items/artifacts/006-arm-C-prod-ptpcfix-1104T0334.probe.jsonl.gz)
- [007-arm-C-prod-ptpcfix-1104T0334.longctx-1-16000.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-1104T0334.longctx-1-16000.jsonl.gz)
- [008-score-Cptpcfix.txt](content/items/artifacts/008-score-Cptpcfix.txt)
- [009-arm-C-prod-ptpc0-1104T0134.probe.jsonl.gz](content/items/artifacts/009-arm-C-prod-ptpc0-1104T0134.probe.jsonl.gz)
