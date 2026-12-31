# GLM-5.2 SGLang fused indexer row grouping for K3 verify shapes

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kernel` `engine:sglang` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main-kernel:indexer` `main_propose:analysis` `model:glm-5-2` `moe:routed` `quality:operator-validated` `scope:di` `stage:d`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Align the fused indexer grouping with K3 verification.

## Run and environment

November 9 GLM SGLang v0.5.22, D TP4/DP4 K3, exact tested indexer rows and work distribution. This was not enabled in TP8 PP8 test configurations.

Original run identities: `K5 fused2 K3 operator bench`, `57 TP4 trace`, `57b native gate`, `16k long-prefix native gates 1109T1258-1109T1359`, `C104 AgentX A/B c104-1109T1413 and c104-1109T1505`.

## Results

On K3 verify shapes, changing fused2 grouping from K5 groups of six rows to groups of four and allowing up to 32 groups preserved bit-identical operator output and saved 6–27 us/call on tested shapes. TP4 in-graph traces show 20–27 us/call on affected batch buckets, 0.45–0.57 ms/step across 21 indexer layers. In native-acceptance 16k long-prefix gates (512 requests per run), request-weighted acceptance was 3.404–3.447 in three production runs, 3.375 and 3.376 for the kopt-tp4 bundle, 3.354 for this grouping alone and 3.399 for the absorb configs alone; the source names the grouping as the main suspect for the bundle's about 1.5% lower acceptance and left it unresolved.

Comparison: Compare existing fused2 dispatch (fallback to preshuffle for non-multiple-of-six rows) against group-size-four implementation. In-graph equal-batch comparison with prior absorb-only arm; existing multiples-of-three request counts show no gain. Native acceptance: 16k long-prefix gates of production (three runs), the kopt-tp4 bundle (two runs), this grouping alone and the absorb configs alone (one run each).

Validation: Source records bitwise identical output for operator test. Raw aggregate trace tables kbybs_tp4_kopt_084511 and kbybs_tp4_kopt_tp4 survive. The bundle's gate repeat scored 197/200 on the probe with zero garbles, needle 32/32 and native acceptance 3.62 (production 3.62). Its 2/32 long-prefix runaways were unrelated to the change: a 256-question same-node rerun had 8/256 runaways for production and 6/256 for the bundle (Fisher p = 0.79). The C104 AgentX A/B ran under simulated acceptance 2.99 and was flat in throughput; do not promote a combined serving gain. Independent operator claim is qualified; native long-prefix acceptance is unresolved.

### Retained output and validation examples

- [004-kbybs_tp4_kopt_084511.txt](content/items/artifacts/004-kbybs_tp4_kopt_084511.txt)
- [005-kbybs_tp4_kopt_tp4.txt](content/items/artifacts/005-kbybs_tp4_kopt_tp4.txt)
- [006-overlay-kopt.diff](content/items/artifacts/006-overlay-kopt.diff)
- [007-arm-C-prod-ptpcfix-nohip-kopt-tp4-1109T1248.probe.jsonl.gz](content/items/artifacts/007-arm-C-prod-ptpcfix-nohip-kopt-tp4-1109T1248.probe.jsonl.gz)

## Reproduction

Compare six-row and four-row grouping on the original shapes. Require bit-identical outputs. Inspect the affected in-graph TP4 buckets and count the 21 indexer layers.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-indexer_fused2_bench.py](content/items/artifacts/001-indexer_fused2_bench.py)
- [002-arm-C-prod-ptpcfix-nohip-kopt-tp4.env](content/items/artifacts/002-arm-C-prod-ptpcfix-nohip-kopt-tp4.env)
- [003-arm-C-prod-ptpcfix-nohip-kopt-tp4-trace.env](content/items/artifacts/003-arm-C-prod-ptpcfix-nohip-kopt-tp4-trace.env)
- [006-overlay-kopt.diff](content/items/artifacts/006-overlay-kopt.diff)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `diff -ru ${WIKI_PATH_001}/kit/overlay/maintainer_kf/__init__.py ${WIKI_PATH_001}/kit/overlay-kopt/maintainer_kf/__init__.py` | [006-overlay-kopt.diff](content/items/artifacts/006-overlay-kopt.diff) (line 1) |

## Limitations

The TP8 PP8 configurations did not enable this grouping. Do not extrapolate the trace saving to that layout. Native acceptance with this grouping is unresolved (request-weighted 3.354 against 3.404–3.447 for production in 16k long-prefix gates); check native acceptance on the target workload before deploying it. The C104 AgentX A/B used forced simulated acceptance (SIM_ACCEPT_LEN=2.99), so its 2.990 vs 2.989 does not measure acceptance.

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
