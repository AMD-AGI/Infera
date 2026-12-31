# GLM-5.2 SGLang DCP4 decode runtime stability bundle at C80

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `bottleneck:stability` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Historical record of a DCP4 decode stability check under C80. The Wiki retains the SGLang code of the tested Plan A bundle but not the deployment kit or container image that launched it, so the run cannot be rebuilt from the Wiki alone.

## Run and environment

GLM-5.2 SGLang v0.5.22 PP4 prefill + DCP4 decode, 4+4 MI355X, C80. Production experiment Plan A bundle versus earlier DCP attempts aborting ~6 min into score. Scope is stable DCP deployment enablement and measured memory headroom, not superiority to DPA4. The AgentX timing used simulated acceptance 3.61.

Original run identities: `dcp4-c80`, `dcp4-c80-mem090`, `dcp4a-hc-correct`, `dcp4a-c80 c80-1023T0508`.

## Results

Before at memory .92 and .90, DCP4 aborts with HSA out-of-resources after sudden KV occupancy .19→.96/.16→.98; postcapture headroom 5.42/11.02GB. Plan A raises postcapture headroom 17.45GB (10,864,128 KV tokens), keeps decode allocator stable 274.4–274.9GiB, completes full C80 with 8,012 successful and 5 client invalid, no abort or guard trigger. Independent native quality and stage transport pass. Throughput 30,903 vs DPA4 37,310 (−17.2%), so not a max-tput alternative absent a DCP requirement.

Comparison: Two earlier aborted DCP4 C80 arms, then four-change Plan A bundle: conditional cache reclaim, cross-node pack/queue repair, max running 128 equal graph coverage, split indexer. No individual contribution isolated. DPA4 score supplied for cost boundary only.

Validation: Raw DCP4A GSM8K JSON strict .969674, flexible .971190, smoke 6/6 including repeated long prefix, actual acceptance median 4.53; raw startup text and full benchmark metrics retained. Gate exercised PP cached-prefix transfer path explicitly.

## Reproduction

The Plan A bundle cannot be rebuilt as a whole from the Wiki. Its launch changes are [001-kit-v8-dcp4a.diff](content/items/artifacts/001-kit-v8-dcp4a.diff) lines 1-79, a patch to the `engine/worker.sh` of the deployment kit 2p1d-kit v6-pp4. Neither that kit nor the container image is retained; [result.json](content/result.json) `missing` gives their source locators.

The SGLang tree that both legs mounted over `/sgl-workspace/sglang/python/sglang` (diff lines 70-76) can be rebuilt from public SGLang and the retained files. Start from SGLang `fda84f80b7` on sgl-project/sglang main. Paths are relative to `python/sglang/`. Check each SHA-256 before the next step.

| Step | File | Input | Expected SHA-256 |
| --- | --- | --- | --- |
| 1. Patch | `srt/models/deepseek_v2.py` | [sglang-branch.full.diff](content/items/code/sglang-branch.full.diff), applied with `git apply` at the repository root to all 38 files it names, all under `python/sglang/` | `06a30cc553c19252d91d165332e090497fad5cb5f73febae544c12380a55aacc` |
| 1. Patch | `srt/disaggregation/decode.py` | Same | `0d34bf155f9c0e67b75832b947e121efc847f57c0f36e5a09aa009f5606bb9de` |
| 1. Patch | `srt/disaggregation/mooncake/conn.py` | Same | `3f43403706e61880d4d0507bd975451e3d8b1b13aeb46767b370dff900da0926` |
| 1. Unchanged | `srt/disaggregation/common/dcp_pack.py` | Not named by the diff: the fda84f80b7 file | `5deed0accc510d2ea204819b9a2b4826b546ea6632aa8491755b9e375c0487de` |
| 2. Patch | `srt/models/deepseek_v2.py` | 001-kit-v8-dcp4a.diff lines 80-99, the v0.5.22 PP fix | `a64075e9560a7dbb0c1f6507cefd1cb0804ee2cfae7f9903ee02b8d688cfe913` |
| 2. Patch | `srt/disaggregation/decode.py` | 001-kit-v8-dcp4a.diff lines 100-148, the decode's allocator release | `007d13f0d7c2b62d82759bd0ed725e9b9c10668b6bd0b7de9e924dc0731593e2` |
| 3. Patch | `srt/disaggregation/mooncake/conn.py` | [conn.maintainer-dcpshard2-xferstats2.py.diff](content/items/code/conn.maintainer-dcpshard2-xferstats2.py.diff), applied with `git apply` at the repository root to the step-1 file | `793678ae58912cfd32596af84b09d100a4350836be7d80fa35c1edeeae6e22cd` |
| 3. Copy | `srt/disaggregation/common/dcp_pack.py` | [dcp_pack.maintainer-nowait2.py](content/items/code/dcp_pack.maintainer-nowait2.py) | `ea11ef408aabd0a431239fcaa97328968a8e533fec4f6781c5333e3cdd3c5da5` |

Step 1 gives the `python/sglang/` tree of the overlay commit `93034eba91`: fda84f80b7, the merge of sgl-project/sglang PR #44322, and 31 local commits that include the split decode indexer. The overlay's changes to 15 test files under `test/`, which the kit does not mount, are not retained. In step 2, save each line range as its own patch and apply it with `patch <file>`, because its headers name the overlay rather than repository paths. The kit diff names the two step-3 files as verbatim copies of the original files (lines 149-150). The Wiki retains `dcp_pack.maintainer-nowait2.py` whole; [SOURCE.json](SOURCE.json) records `conn.maintainer-dcpshard2-xferstats2.py` by its digest, and the step-3 diff rebuilds it from the step-1 `conn.py`. The retained [startup text](content/items/artifacts/005-decode-startup-and-xfer.txt) shows their `[maintainer-xfer]` statistics. The source records no digest of the mounted tree. Contributor and maintainer names are replaced throughout, including in the `MAINTAINER_*` setting names and the `[maintainer-xfer]` log tag, so the step-3 files, the kit diff and the startup text agree with each other but differ from the mounted originals in those names. These steps therefore rebuild the overlay that the kit diff describes, not a digest-checked copy of the mounted tree.

Launch settings, from 001-kit-v8-dcp4a.diff: the prefill sets `MAINTAINER_DCP_SHARD=room MAINTAINER_PACK_NOWAIT=2 MAINTAINER_XFER_STATS=1`, which only the two step-3 files read, and `--max-running-requests 256`. The decode sets `SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1 SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1`, `--tp-size` and `--dcp-size` equal to its GPU count (4), and `--mem-fraction-static 0.90 --cuda-graph-max-bs-decode 128 --max-running-requests 128`. The [dcp-pack-fix](../dcp-pack-fix/README.md) Handoff describes the same pack change as an approximate patch whose gate is renamed `DCP_PACK_NOWAIT`. With this kit's `MAINTAINER_PACK_NOWAIT=2`, that patch leaves the pack change off, so use the retained file. The hashed transfer-queue shard has code only in the step-3 `conn.py`, that is in [conn.maintainer-dcpshard2-xferstats2.py.diff](content/items/code/conn.maintainer-dcpshard2-xferstats2.py.diff).

Verify postcapture free memory, graph coverage through 128 running requests, PP prefix transfer and allocator stability through the full score window.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `MODEL=${WIKI_PATH_001}` | [002-engine-config.env](content/items/artifacts/002-engine-config.env) (line 4) |
| `WIKI_PATH_002` | `WORK_DIR=${WIKI_PATH_002}` | [002-engine-config.env](content/items/artifacts/002-engine-config.env) (line 7) |
| `WIKI_PATH_003` | `INFMAX_CONTAINER_WORKSPACE=${WIKI_PATH_003}` | [007-runtime.env](content/items/artifacts/007-runtime.env) (line 1) |
| `WIKI_PATH_004` | `AGENTIC_OUTPUT_DIR=${WIKI_PATH_004}` | [007-runtime.env](content/items/artifacts/007-runtime.env) (line 43) |
| `WIKI_PATH_005` | `AIPERF_RUNTIME_DIR=${WIKI_PATH_005}` | [007-runtime.env](content/items/artifacts/007-runtime.env) (line 44) |
| `WIKI_PATH_006` | `AIPERF_DATASET_MMAP_CACHE_DIR=${WIKI_PATH_006}` | [007-runtime.env](content/items/artifacts/007-runtime.env) (line 45) |
| `WIKI_PATH_007` | `MPLCONFIGDIR=${WIKI_PATH_007}` | [007-runtime.env](content/items/artifacts/007-runtime.env) (line 46) |
| `WIKI_PATH_008` | `HF_HOME=${WIKI_PATH_008}` | [007-runtime.env](content/items/artifacts/007-runtime.env) (line 47) |
| `WIKI_PATH_009` | `UV_PYTHON_INSTALL_DIR=${WIKI_PATH_009}` | [007-runtime.env](content/items/artifacts/007-runtime.env) (line 48) |
| `WIKI_PATH_010` | `UV_CONSTRAINT=${WIKI_PATH_010}` | [007-runtime.env](content/items/artifacts/007-runtime.env) (line 49) |
| `WIKI_PATH_011` | `XDG_CACHE_HOME=${WIKI_PATH_011}` | [007-runtime.env](content/items/artifacts/007-runtime.env) (line 50) |
| `WIKI_PATH_012` | `XDG_CONFIG_HOME=${WIKI_PATH_012}` | [007-runtime.env](content/items/artifacts/007-runtime.env) (line 51) |
| `WIKI_PATH_013` | `${WIKI_PATH_013} profile --scenario inferencex-agentx-mvp --url http://192.0.2.1:2830` | [009-benchmark_command.txt](content/items/artifacts/009-benchmark_command.txt) (line 1) |
| `WIKI_PATH_014` | `:27201/metrics http://192.0.2.2:27301/metrics --output-artifact-dir ${WIKI_PATH_014} --public-dataset semianalysis_cc_traces_weka_062126` | [009-benchmark_command.txt](content/items/artifacts/009-benchmark_command.txt) (line 1) |

## Limitations

The four changes have no independent attribution. DPA4 delivered better throughput in the historical comparison.

Individual A bundle effect not isolated; an ablation is a future experiment, not evidence of a missing source Handoff.

The deployment kit 2p1d-kit v6-pp4 and the container image are not retained, so the engine launch cannot be rebuilt from the Wiki alone. [result.json](content/result.json) `missing` gives their source locators.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-kit-v8-dcp4a.diff](content/items/artifacts/001-kit-v8-dcp4a.diff)
- [002-engine-config.env](content/items/artifacts/002-engine-config.env)
- [003-smoke.jsonl](content/items/artifacts/003-smoke.jsonl)
- [004-gsm8k-results.json](content/items/artifacts/004-gsm8k-results.json)
- [005-decode-startup-and-xfer.txt](content/items/artifacts/005-decode-startup-and-xfer.txt)
- [006-agentx_conc80.json](content/items/artifacts/006-agentx_conc80.json)
- [007-runtime.env](content/items/artifacts/007-runtime.env)
- [008-engine-config.env](content/items/artifacts/008-engine-config.env)
- [009-benchmark_command.txt](content/items/artifacts/009-benchmark_command.txt)
- [010-decode.prom](content/items/artifacts/010-decode.prom)
- [Attribution and license notice](content/items/code/NOTICE.md)
- [sglang-branch.full.diff](content/items/code/sglang-branch.full.diff), the `python/sglang/` part of SGLang overlay commit 93034eba91 against fda84f80b7
- [conn.maintainer-dcpshard2-xferstats2.py.diff](content/items/code/conn.maintainer-dcpshard2-xferstats2.py.diff), the mounted transfer-queue and statistics file as a diff against the step-1 `conn.py`
- [dcp_pack.maintainer-nowait2.py](content/items/code/dcp_pack.maintainer-nowait2.py), the mounted pack file
