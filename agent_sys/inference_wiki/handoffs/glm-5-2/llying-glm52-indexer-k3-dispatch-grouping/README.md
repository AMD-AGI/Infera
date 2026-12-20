# GLM-5.2 indexer k3 dispatch grouping

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:indexer` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 9 GLM SGLang v0.5.22, D TP4/DP4 K3, exact tested indexer rows and work distribution. This was not enabled in TP8 PP8 test configurations.

Original run identities: `K5 fused2 K3 operator bench`, `57 TP4 trace`, `57b native gate`.

## Results

On K3 verify shapes, changing fused2 grouping from K5 groups of six rows to groups of four and allowing up to 32 groups preserved bit-identical operator output and saved 6–27 us/call on tested shapes. TP4 in-graph traces show 20–27 us/call on affected batch buckets, 0.45–0.57 ms/step across 21 indexer layers.

Comparison: Compare existing fused2 dispatch (fallback to preshuffle for non-multiple-of-six rows) against group-size-four implementation. In-graph equal-batch comparison with prior absorb-only arm; existing multiples-of-three request counts show no gain.

Validation: Source records bitwise identical output for operator test. Raw aggregate trace tables kbybs_tp4_kopt_084511 and kbybs_tp4_kopt_tp4 survive. Gate repeat 197/200, zero garbles but 2 long-prefix runaway cases in combined bundle; do not promote combined serving gain. Independent operator claim is qualified.

### Retained output and validation examples

- [004-kbybs_tp4_kopt_084511.txt](content/items/artifacts/004-kbybs_tp4_kopt_084511.txt)
- [005-kbybs_tp4_kopt_tp4.txt](content/items/artifacts/005-kbybs_tp4_kopt_tp4.txt)
- [006-overlay-kopt.diff](content/items/artifacts/006-overlay-kopt.diff)
- [007-arm-C-prod-ptpcfix-nohip-kopt-tp4-1109T1248.probe.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-nohip-kopt-tp4-1109T1248.probe.jsonl.gz)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-indexer_fused2_bench.py](content/items/artifacts/001-indexer_fused2_bench.py)
- [002-arm-C-prod-ptpcfix-nohip-kopt-tp4.env](content/items/artifacts/002-arm-C-prod-ptpcfix-nohip-kopt-tp4.env)
- [003-arm-C-prod-ptpcfix-nohip-kopt-tp4-trace.env](content/items/artifacts/003-arm-C-prod-ptpcfix-nohip-kopt-tp4-trace.env)
- [006-overlay-kopt.diff](content/items/artifacts/006-overlay-kopt.diff)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `diff -ru ${WIKI_PATH_001} ${WIKI_PATH_002}` | [006-overlay-kopt.diff](content/items/artifacts/006-overlay-kopt.diff) (line 1) |
| `WIKI_PATH_002` | `diff -ru ${WIKI_PATH_001} ${WIKI_PATH_002}` | [006-overlay-kopt.diff](content/items/artifacts/006-overlay-kopt.diff) (line 1) |
| `WIKI_PATH_003` | `diff -ru ${WIKI_PATH_003} ${WIKI_PATH_004}` | [006-overlay-kopt.diff](content/items/artifacts/006-overlay-kopt.diff) (line 14) |
| `WIKI_PATH_004` | `diff -ru ${WIKI_PATH_003} ${WIKI_PATH_004}` | [006-overlay-kopt.diff](content/items/artifacts/006-overlay-kopt.diff) (line 14) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-indexer_fused2_bench.py](content/items/artifacts/001-indexer_fused2_bench.py)
- [002-arm-C-prod-ptpcfix-nohip-kopt-tp4.env](content/items/artifacts/002-arm-C-prod-ptpcfix-nohip-kopt-tp4.env)
- [003-arm-C-prod-ptpcfix-nohip-kopt-tp4-trace.env](content/items/artifacts/003-arm-C-prod-ptpcfix-nohip-kopt-tp4-trace.env)
- [004-kbybs_tp4_kopt_084511.txt](content/items/artifacts/004-kbybs_tp4_kopt_084511.txt)
- [005-kbybs_tp4_kopt_tp4.txt](content/items/artifacts/005-kbybs_tp4_kopt_tp4.txt)
- [006-overlay-kopt.diff](content/items/artifacts/006-overlay-kopt.diff)
- [007-arm-C-prod-ptpcfix-nohip-kopt-tp4-1109T1248.probe.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-nohip-kopt-tp4-1109T1248.probe.jsonl.gz)
