# GLM-5.2 SGLang HiCache write-back quota and backup copy cost

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main-kernel:kv-copy` `main_propose:analysis` `model:glm-5-2` `moe:routed` `quality:operator-validated` `scope:di` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Measure the cost and correctness of larger HiCache backup batches.

## Run and environment

October 29 GLM-5.2 SGLang v0.5.22 MI355X PP4 prefill HiCache write-back on production-size MLA and indexer backup. Main repeat November 10. The separate E1/E10 AgentX timing used simulated acceptance 2.99.

Original run identities: `test_e10_backup_patch-1029T0701`, `E1`, `E10`.

## Results

Real host backup method with 75 victims: quota 2 to 16 reduced KV copy 278.0 to 125.4 ms (about 49 GB/s for 6.14 GB), indexer 15.1 to 8.6 ms; source reports byte-identical copy. The main-image repeat measured 265.4 ms at quota 2, 126.7 ms at quota 16 and 126.6 ms with the default of 16. The 0.35 GB indexer copy was timed separately. E1-to-E10 source performance comparison reports 49,719 to 51,374 tok/s/GPU and −28% summed eviction time, but the admitted operator scope is the exact verified copy.

Comparison: Call same real backup methods and victim shapes with quota 2 versus 16; verify copy read-back equality and measure elapsed. Serving comparison is supplementary historical context.

Validation: test_e10_backup_patch-1029T0701.txt records actual method receiving quota, timings and copy check. Patch diff and production env exist. Main-repeat report confirms effective default and env control. No new serving quality claim is inferred.

### Retained output and validation examples

- [001-test_e10_backup_patch-1029T0701.txt](content/items/artifacts/001-test_e10_backup_patch-1029T0701.txt)
- [005-run-llr37-v3-evict512k-bq16-c104.txt](content/items/artifacts/005-run-llr37-v3-evict512k-bq16-c104.txt)
- [006-run-llr37-v3-evict512k-c104.txt](content/items/artifacts/006-run-llr37-v3-evict512k-c104.txt)

## Reproduction

Run the same 75-victim backup at quotas 2 and 16. Time KV and indexer copies separately, verify copied bytes, then compare the later main-image repeat.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [002-hicache-backup-quota.patch](content/items/artifacts/002-hicache-backup-quota.patch)
- [003-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/003-site-llr35-v3-evict512k-bq16.env)
- [004-site-llr35-v3-evict512k.env](content/items/artifacts/004-site-llr35-v3-evict512k.env)
- [008-hicache-backup-quota.diff](content/items/artifacts/008-hicache-backup-quota.diff)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `. ${WIKI_PATH_001}` | [003-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/003-site-llr35-v3-evict512k-bq16.env) (line 5) |
| `WIKI_PATH_002` | `K=${WIKI_PATH_002}` | [003-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/003-site-llr35-v3-evict512k-bq16.env) (line 6) |
| `WIKI_PATH_003` | `. ${WIKI_PATH_003}` | [004-site-llr35-v3-evict512k.env](content/items/artifacts/004-site-llr35-v3-evict512k.env) (line 4) |
| `WIKI_PATH_004` | `K=${WIKI_PATH_004}` | [004-site-llr35-v3-evict512k.env](content/items/artifacts/004-site-llr35-v3-evict512k.env) (line 5) |
| `WIKI_PATH_005` | `== llr37-v3-evict512k-bq16 run=${WIKI_PATH_005} window 2026-10-29 12:14:46 .. 13:14:46` | [005-run-llr37-v3-evict512k-bq16-c104.txt](content/items/artifacts/005-run-llr37-v3-evict512k-bq16-c104.txt) (line 1) |
| `WIKI_PATH_006` | `== llr37-v3-evict512k run=${WIKI_PATH_006} window 2026-10-27 21:56:07 .. 22:56:07` | [006-run-llr37-v3-evict512k-c104.txt](content/items/artifacts/006-run-llr37-v3-evict512k-c104.txt) (line 1) |

## Limitations

The observed serving score comes from the broader E1/E10 comparison. This check qualifies the copy operation.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-test_e10_backup_patch-1029T0701.txt](content/items/artifacts/001-test_e10_backup_patch-1029T0701.txt)
- [002-hicache-backup-quota.patch](content/items/artifacts/002-hicache-backup-quota.patch)
- [003-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/003-site-llr35-v3-evict512k-bq16.env)
- [004-site-llr35-v3-evict512k.env](content/items/artifacts/004-site-llr35-v3-evict512k.env)
- [005-run-llr37-v3-evict512k-bq16-c104.txt](content/items/artifacts/005-run-llr37-v3-evict512k-bq16-c104.txt)
- [006-run-llr37-v3-evict512k-c104.txt](content/items/artifacts/006-run-llr37-v3-evict512k-c104.txt)
- [008-hicache-backup-quota.diff](content/items/artifacts/008-hicache-backup-quota.diff)
