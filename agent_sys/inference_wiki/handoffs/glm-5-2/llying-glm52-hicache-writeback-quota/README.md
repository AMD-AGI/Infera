# GLM-5.2 hicache writeback quota

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main-kernel:kv-copy` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:p`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/kernel_profiling/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

October 29 GLM-5.2 SGLang v0.5.22 MI355X PP4 prefill HiCache write-back on production-size MLA and indexer backup. Main repeat November 10.

Original run identities: `test_e10_backup_patch-1029T0701`, `E1`, `E10`.

## Results

Real host backup method with 75 victims: quota 2 to 16 reduced KV copy 278.0 to 125.4 ms (about 49 GB/s for 6.14 GB), indexer 15.1 to 8.6 ms; source reports byte-identical copy. Main-image unit repeat 265.4 to 126.6 ms at the same KV size. E1-to-E10 source performance comparison reports 49,719 to 51,374 tok/s/GPU and −28% summed eviction time, but the admitted operator scope is the exact verified copy.

Comparison: Call same real backup methods and victim shapes with quota 2 versus 16; verify copy read-back equality and measure elapsed. Serving comparison is supplementary historical context.

Validation: test_e10_backup_patch-1029T0701.txt records actual method receiving quota, timings and copy check. Patch diff and production env exist. Main-repeat report confirms effective default and env control. No new serving quality claim is inferred.

### Retained output and validation examples

- [001-test_e10_backup_patch-1029T0701.txt](content/items/artifacts/001-test_e10_backup_patch-1029T0701.txt)
- [005-run-llr37-v3-evict512k-bq16-c104.txt](content/items/artifacts/005-run-llr37-v3-evict512k-bq16-c104.txt)
- [006-run-llr37-v3-evict512k-c104.txt](content/items/artifacts/006-run-llr37-v3-evict512k-c104.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [002-hicache-backup-quota.patch](content/items/artifacts/002-hicache-backup-quota.patch)
- [003-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/003-site-llr35-v3-evict512k-bq16.env)
- [004-site-llr35-v3-evict512k.env](content/items/artifacts/004-site-llr35-v3-evict512k.env)
- [008-hicache-backup-quota.diff](content/items/artifacts/008-hicache-backup-quota.diff)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `. ${WIKI_PATH_001}` | [003-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/003-site-llr35-v3-evict512k-bq16.env) (line 5) |
| `WIKI_PATH_002` | `K=${WIKI_PATH_002}` | [003-site-llr35-v3-evict512k-bq16.env](content/items/artifacts/003-site-llr35-v3-evict512k-bq16.env) (line 6) |
| `WIKI_PATH_003` | `. ${WIKI_PATH_003}` | [004-site-llr35-v3-evict512k.env](content/items/artifacts/004-site-llr35-v3-evict512k.env) (line 4) |
| `WIKI_PATH_004` | `K=${WIKI_PATH_004}` | [004-site-llr35-v3-evict512k.env](content/items/artifacts/004-site-llr35-v3-evict512k.env) (line 5) |
| `WIKI_PATH_005` | `== llr37-v3-evict512k-bq16  run=${WIKI_PATH_005}  window 2026-10-29 12:14:46 .. 13:14:46` | [005-run-llr37-v3-evict512k-bq16-c104.txt](content/items/artifacts/005-run-llr37-v3-evict512k-bq16-c104.txt) (line 1) |
| `WIKI_PATH_006` | `== llr37-v3-evict512k  run=${WIKI_PATH_006}  window 2026-10-27 21:56:07 .. 22:56:07` | [006-run-llr37-v3-evict512k-c104.txt](content/items/artifacts/006-run-llr37-v3-evict512k-c104.txt) (line 1) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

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
