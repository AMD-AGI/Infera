# GLM-5.2 SGLang PTPC FP8 draft MoE backport and native acceptance

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:moe` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Verify restored draft acceptance after the PTPC backport.

## Run and environment

November 4 SGLang v0.5.22 GLM-5.2 MXFP4 two-node 4+4 C104 production variant, target precision unchanged, draft PTPC FP8 path. The AgentX timing used simulated acceptance 2.99.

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

Compare the repaired and disabled PTPC gates while holding target precision fixed. Recount the 200 native answers and garbles, then inspect the separate C104 score.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- 001-pr45800.diff: not shipped, unchanged upstream diff. sgl-project/sglang [PR #45800](https://github.com/sgl-project/sglang/pull/45800): `git diff 1776e2dcf8ec663054901e0e371eedd546cd00f3 1c75d47874a36768bd378ea6d850f046bc2f7ba1` for `python/sglang/srt/models/glm4_moe.py`, `test/registered/unit/models/test_glm_nextn_moe_ptpc.py`
- 002-glm4_moe.pr45800.diff: not shipped, unchanged upstream diff. sgl-project/sglang [PR #45800](https://github.com/sgl-project/sglang/pull/45800): `git diff --relative=python/sglang/srt/models 1776e2dcf8ec663054901e0e371eedd546cd00f3 1c75d47874a36768bd378ea6d850f046bc2f7ba1` for `python/sglang/srt/models/glm4_moe.py`
- [003-arm-C-prod-ptpcfix.env](content/items/artifacts/003-arm-C-prod-ptpcfix.env)
- [004-32g-acc-ptpcfix.sh](content/items/artifacts/004-32g-acc-ptpcfix.sh)
- [005-32h-opt-Cptpcfix.sh](content/items/artifacts/005-32h-opt-Cptpcfix.sh)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `PROBE_N=200 LONGCTX_SPECS="16000:64" EVAL=0 exec bash ${WIKI_PATH_001} acc-ptpcfix 30 gate arm-C-prod-ptpcfix.env` | [004-32g-acc-ptpcfix.sh](content/items/artifacts/004-32g-acc-ptpcfix.sh) (line 3) |
| `WIKI_PATH_002` | `o=${WIKI_PATH_002}` | [005-32h-opt-Cptpcfix.sh](content/items/artifacts/005-32h-opt-Cptpcfix.sh) (line 3) |
| `WIKI_PATH_003` | `== run=${WIKI_PATH_003} window 2026-11-04 04:06:37 .. 2026-11-04 05:06:37` | [008-score-Cptpcfix.txt](content/items/artifacts/008-score-Cptpcfix.txt) (line 1) |

## Limitations

The measured correctness repair is larger than the noisy single-run throughput difference. Do not credit the score change independently.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- 001-pr45800.diff: not shipped, unchanged upstream diff. sgl-project/sglang [PR #45800](https://github.com/sgl-project/sglang/pull/45800): `git diff 1776e2dcf8ec663054901e0e371eedd546cd00f3 1c75d47874a36768bd378ea6d850f046bc2f7ba1` for `python/sglang/srt/models/glm4_moe.py`, `test/registered/unit/models/test_glm_nextn_moe_ptpc.py`
- 002-glm4_moe.pr45800.diff: not shipped, unchanged upstream diff. sgl-project/sglang [PR #45800](https://github.com/sgl-project/sglang/pull/45800): `git diff --relative=python/sglang/srt/models 1776e2dcf8ec663054901e0e371eedd546cd00f3 1c75d47874a36768bd378ea6d850f046bc2f7ba1` for `python/sglang/srt/models/glm4_moe.py`
- [003-arm-C-prod-ptpcfix.env](content/items/artifacts/003-arm-C-prod-ptpcfix.env)
- [004-32g-acc-ptpcfix.sh](content/items/artifacts/004-32g-acc-ptpcfix.sh)
- [005-32h-opt-Cptpcfix.sh](content/items/artifacts/005-32h-opt-Cptpcfix.sh)
- [006-arm-C-prod-ptpcfix-1104T0334.probe.jsonl.gz](content/items/artifacts/006-arm-C-prod-ptpcfix-1104T0334.probe.jsonl.gz)
- [007-arm-C-prod-ptpcfix-1104T0334.longctx-1-16000.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-1104T0334.longctx-1-16000.jsonl.gz)
- [008-score-Cptpcfix.txt](content/items/artifacts/008-score-Cptpcfix.txt)
- [009-arm-C-prod-ptpc0-1104T0134.probe.jsonl.gz](content/items/artifacts/009-arm-C-prod-ptpc0-1104T0134.probe.jsonl.gz)
