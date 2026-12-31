# GLM-5.2 SGLang absorbed MLA BMM retune for small verify shapes

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main-kernel:gemm` `main-kernel:mla` `main_propose:analysis` `model:glm-5-2` `moe:routed` `quality:operator-validated` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/gemm_retune/README.md).

## Purpose

Retune the absorbed MLA BMM at small verify shapes.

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
- [glm52-kernel-cost-roofline-review/011-kbybs_tp4_baseline.txt](../glm52-kernel-cost-roofline-review/content/items/artifacts/011-kbybs_tp4_baseline.txt)
- [glm52-indexer-k3-dispatch-grouping/004-kbybs_tp4_kopt_084511.txt](../glm52-indexer-k3-dispatch-grouping/content/items/artifacts/004-kbybs_tp4_kopt_084511.txt)
- [009-arm-C-prod-ptpcfix-nohip-kopt-absorb-1109T0904.probe.jsonl.gz](content/items/artifacts/009-arm-C-prod-ptpcfix-nohip-kopt-absorb-1109T0904.probe.jsonl.gz)

## Reproduction

Use the TP4 K3 production buckets. Compare W_vc and W_kc timing at the 40 dB SQNR floor. Recount the absorb-only 200-question native probe.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-absorb_bench.py](content/items/artifacts/001-absorb_bench.py)
- [008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env](content/items/artifacts/008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `KOPT_CFG=${WIKI_PATH_001}` | [008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env](content/items/artifacts/008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env) (line 5) |

## Limitations

The smaller standalone BMM times qualify the tested shapes. Serving gain requires a separate controlled comparison.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-absorb_bench.py](content/items/artifacts/001-absorb_bench.py)
- [002-absorb_sweep.json](content/items/artifacts/002-absorb_sweep.json)
- [003-absorb_pick_kc.json](content/items/artifacts/003-absorb_pick_kc.json)
- [004-absorb_pick_vc.json](content/items/artifacts/004-absorb_pick_vc.json)
- [005-absorb_bucket_pick.txt](content/items/artifacts/005-absorb_bucket_pick.txt)
- [glm52-kernel-cost-roofline-review/011-kbybs_tp4_baseline.txt](../glm52-kernel-cost-roofline-review/content/items/artifacts/011-kbybs_tp4_baseline.txt)
- [glm52-indexer-k3-dispatch-grouping/004-kbybs_tp4_kopt_084511.txt](../glm52-indexer-k3-dispatch-grouping/content/items/artifacts/004-kbybs_tp4_kopt_084511.txt)
- [008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env](content/items/artifacts/008-arm-C-prod-ptpcfix-nohip-kopt-absorb.env)
- [009-arm-C-prod-ptpcfix-nohip-kopt-absorb-1109T0904.probe.jsonl.gz](content/items/artifacts/009-arm-C-prod-ptpcfix-nohip-kopt-absorb-1109T0904.probe.jsonl.gz)
