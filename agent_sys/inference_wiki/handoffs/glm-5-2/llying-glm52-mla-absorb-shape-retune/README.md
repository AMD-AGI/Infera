# GLM-5.2 mla absorb shape retune

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:gemm` `main-kernel:mla` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/gemm_retune/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 9 GLM SGLang v0.5.22, D TP4, production observed batch and K3 verify dimensions. Measurements include small bucket sweep, live shape selection and matched in-graph timing.

Original run identities: `absorb BMM sweep`, `51 absorb-only trace`, `53 absorb gate`.

## Results

Retuning underfilled absorbed MLA BMM to production shape/small-row buckets gave W_vc 16.0 to 9.1 us and W_kc 18.7 to 14.9 us. In the TP4 trace absorb step 3.09 to 2.14 ms. Operator sweep required SQNR >=40 dB; raw 200-probe absorb-only arm recount 196 correct and zero garbled.

Comparison: Existing AITER fixed 64×256 tile with insufficient CU occupancy versus measured Triton per-bucket configs, controlled absorb-only arm and baseline trace.

Validation: The retained actual sweep JSONs, selected bucket tables, independently read absorb-only probe 196/200 with no garble, and raw aggregate kbybs traces support operator and in-graph claims. No end-to-end throughput claim.

### Retained output and validation examples

- [002-absorb_sweep.json](content/items/artifacts/002-absorb_sweep.json)
- [003-absorb_pick_kc.json](content/items/artifacts/003-absorb_pick_kc.json)
- [004-absorb_pick_vc.json](content/items/artifacts/004-absorb_pick_vc.json)
- [005-absorb_bucket_pick.txt](content/items/artifacts/005-absorb_bucket_pick.txt)
- [006-kbybs_tp4_baseline.txt](content/items/artifacts/006-kbybs_tp4_baseline.txt)
- [007-kbybs_tp4_kopt_084511.txt](content/items/artifacts/007-kbybs_tp4_kopt_084511.txt)
- [009-arm-C-prod-ptpcfix-nohip-kopt-absorb-1109T0904.probe.jsonl.gz](content/items/artifacts/009-arm-C-prod-ptpcfix-nohip-kopt-absorb-1109T0904.probe.jsonl.gz)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [001-absorb_bench.py](content/items/artifacts/001-absorb_bench.py)
- [008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env](content/items/artifacts/008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `KOPT_CFG=${WIKI_PATH_001}` | [008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env](content/items/artifacts/008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env) (line 5) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-absorb_bench.py](content/items/artifacts/001-absorb_bench.py)
- [002-absorb_sweep.json](content/items/artifacts/002-absorb_sweep.json)
- [003-absorb_pick_kc.json](content/items/artifacts/003-absorb_pick_kc.json)
- [004-absorb_pick_vc.json](content/items/artifacts/004-absorb_pick_vc.json)
- [005-absorb_bucket_pick.txt](content/items/artifacts/005-absorb_bucket_pick.txt)
- [006-kbybs_tp4_baseline.txt](content/items/artifacts/006-kbybs_tp4_baseline.txt)
- [007-kbybs_tp4_kopt_084511.txt](content/items/artifacts/007-kbybs_tp4_kopt_084511.txt)
- [008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env](content/items/artifacts/008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env)
- [009-arm-C-prod-ptpcfix-nohip-kopt-absorb-1109T0904.probe.jsonl.gz](content/items/artifacts/009-arm-C-prod-ptpcfix-nohip-kopt-absorb-1109T0904.probe.jsonl.gz)
