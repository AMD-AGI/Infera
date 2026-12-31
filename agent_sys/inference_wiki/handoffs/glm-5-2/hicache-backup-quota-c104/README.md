# Qualified write-back copy quota in the historical PP4/DPA4 C104 stack

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cache` `bottleneck:capacity` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:kv-copy` `main_propose:analysis` `main_propose:e2e` `method:cache` `model:glm-5-2` `moe:routed` `quality:operator-validated` `scope:di` `stage:kv` `stage:p` `workload:agentic`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md). The [kernel profiling Task](../../../tasks/kernel_profiling/README.md) covers the operator copy check.

## Purpose

Qualified write-back copy quota in the historical PP4/DPA4 C104 stack.

## Run and environment

GLM-5.2-MXFP4 on two 4-GPU serving legs (MI355X): PP4 prefill and TP4/DP4 DPA decode, C104, 3600-second AgentX scored windows. SGLang image v0522-fdbafb60, paired-node image digest recorded only as prefix 509b8427. K3 MTP, synthetic AL 2.99 during scoring; native gates used real output.

### Additional run details

October 29 GLM-5.2 SGLang v0.5.22 MI355X PP4 prefill HiCache write-back operator check on production-size MLA and indexer backup; main-image repeat November 10. Original run identities: `test_e10_backup_patch-1029T0701`, `E1`, `E10`.

## Results

E1 reference c104-1027T2133 scored 49,807 total tok/s/GPU; repeat c104-1028T0204 scored 49,631. E10 c104-1029T1152 scored 51,374 (+3.3% vs reference mean 49,719). Per-stage mean eviction ms changed 456/308/355/331 to 358/195/259/225. Independent copy verification was byte-identical at quota 1–64; 6.5 GB copy 278→125 ms. E10 capped-pool native gate PASS with smoke 6/6 (required by the recorded gate script), probe accuracy .985, 0 garbles, four bad starts, and two 64/64 needle passes; long-prefix math 62/64 and 63/64. Source baseline had the same low-frequency bad-start limitation.

[Structured evidence](content/items/result/summary.json).

### Additional checks

Real host backup method with 75 victims: quota 2 to 16 reduced the KV copy (6.14 GB) from 278.0 to 125.4 ms, about 49 GB/s, and the separately timed indexer copy (0.35 GB) from 15.1 to 8.6 ms; destination rows and pages were exact and those outside them untouched ([001-test_e10_backup_patch-1029T0701.txt](content/items/artifacts/001-test_e10_backup_patch-1029T0701.txt)). The main-image repeat measured the KV copy at 265.4 ms with quota 2, 126.7 ms with 16 set explicitly and 126.6 ms with the default of 16.

Comparison: the same real backup methods and victim shapes at quota 2 versus 16, with copy read-back equality and elapsed time. The log records that both methods receive the quota, and the main-image repeat confirms the effective default and the environment control. No new serving quality claim is inferred.

## Reproduction

Start from the corrected historical llr37 configuration with the PP chunk-wait v3 and E1 headroom. Apply the exact two-file HiCache backup quota patch in the matching host-pool source. Set SGLANG_HICACHE_BACKUP_BLOCK_QUOTA=16 (incumbent 2). Validate bytes and untouched sentinels on the actual write-back call, then force the eviction path with the documented capped-pool gate. Use the archived gate_pass2.py against the original format of the quick_correct output; deploy matched independent scored windows on the target allocated nodes. See the original source excerpts and strictly retain C104/3600 s and paired topology when comparing.

### Additional replay inputs

Run the same 75-victim backup at quotas 2 and 16. Time the KV and indexer copies separately, verify the copied bytes, then compare the later main-image repeat. The scoring site file [002-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/002-site-llr35-v3-evict512k-bq16.env) adds the two patched host-pool files and the quota to the E1 site file [003-site-llr35-v3-evict512k.env](content/items/artifacts/003-site-llr35-v3-evict512k.env).

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `. ${WIKI_PATH_001}` | [002-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/002-site-llr35-v3-evict512k-bq16.env) (line 5) |
| `WIKI_PATH_002` | `K=${WIKI_PATH_002}` | [002-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/002-site-llr35-v3-evict512k-bq16.env) (line 6) |
| `WIKI_PATH_003` | `. ${WIKI_PATH_003}` | [003-site-llr35-v3-evict512k.env](content/items/artifacts/003-site-llr35-v3-evict512k.env) (line 4) |
| `WIKI_PATH_004` | `K=${WIKI_PATH_004}` | [003-site-llr35-v3-evict512k.env](content/items/artifacts/003-site-llr35-v3-evict512k.env) (line 5) |

## Limitations

Historical v0.5.22 serving result with one E10 candidate and two E1 controls, synthetic acceptance, applicable capped-pool native gate. Score windows are not native semantic evals. E1 earlier capped strict no-garble gate failed with four garbles also present in no-E1 control; the original source attributes this to a shared baseline race. Raw execution gate log and scoring JSON are not present in this source checkout; actual recorded summaries and gate code are retained. No claim of whole-stack strict correctness or current-main speedup.

### Additional scope limits

This Handoff holds two separately qualified scopes. The operator check qualifies the copy operation only: copy time and byte identity through the real backup methods. The serving score comes from the broader E1/E10 comparison above, with its own controls and native gate.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Source artifact 1](content/items/result/source/run-llr37-v3-evict512k-c104.txt)
- [Source artifact 2](content/items/result/source/run-llr37-v3-evict512k-r2-c104.txt)
- [Source artifact 3](content/items/result/source/run-llr37-v3-evict512k-bq16-c104.txt)
- [Source artifact 4](content/items/result/source/E10-gate-and-comparison.txt)
- [Source artifact 5](content/items/code/hicache-backup-quota.patch)
- [Source artifact 6](content/items/code/gate_pass2.py)

- [Native baseline, experiment and tuning records](content/items/native-records/README.md).

### Additional measurements and inputs

- [001-test_e10_backup_patch-1029T0701.txt](content/items/artifacts/001-test_e10_backup_patch-1029T0701.txt)
- [002-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/002-site-llr35-v3-evict512k-bq16.env)
- [003-site-llr35-v3-evict512k.env](content/items/artifacts/003-site-llr35-v3-evict512k.env)

The upstream draft and the main-image repeat are original reports recorded by digest in [SOURCE.json](SOURCE.json).
