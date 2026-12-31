# GLM-5.2 SGLang Mooncake notification QP resources at PD startup

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Check whether notification QP pressure blocks worker registration.

## Run and environment

November 21 SGLang PD startup diagnostics on the stock InferenceX PR 5138 image (lmsysorg/sglang-rocm v0.5.23-rocm720-mi35x-20261117: SGLang 703e763d with stock Mooncake 748af1a5, whose native RDMA notifications are on by default), plus this cluster's site layer on every run: GEM-backed KV allocation through LD_PRELOAD, the image libionic replaced by 54.0-187 and MC_DISABLE_HIP=1. Startup was tested on 2P1D and 1P1D configurations.

Original run identities: `diag-2p1d-asis`, `diag-2p1d-n0`, `diag-1p1d-asis`, `diag-1p1d-n0`.

## Results

On the historical SGLang experiment, 2P1D original startup exited with 618 notification-QP initialization errors, 626 ERR_MEMORY and 606 QP transition failures on decode; the same pair with MC_RDMA_NOTIFY_ENABLED=0 reported zero for all three and healthy startup. 1P1D original was also unable to register the worker, at 968/976/956, and the notify-disabled arm was healthy on its observed pair.

Comparison: 2P1D same-node-pair startup diagnostic, same recipe except notification QP enablement. 1P1D corroboration used a different node pair and is not an isolated paired comparison.

Validation: The persisted points.jsonl records success/failure, per-role errors and Found 8 HCAs. Source code path confirms SGLang PD notifications through ZMQ. Claim is startup/transport functionality, not throughput or a general recommendation for consumers of Mooncake notification APIs.

### Retained output and validation examples

- [001-points.jsonl](content/items/artifacts/001-points.jsonl)

## Reproduction

Compare the same 2P1D pair before and after disabling notifications. Count notification initialization, ERR_MEMORY and QP transition failures. Review the 1P1D startup separately.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher. Supply the allocation, working directory, partition, account, QoS and output path at submission. Replace placeholders before submitting the batch file.

### Retained execution inputs

- [002-diag2n.sbatch](content/items/artifacts/002-diag2n.sbatch)
- [003-diag2n-1p1d.sbatch](content/items/artifacts/003-diag2n-1p1d.sbatch)
- [004-lib.sh](content/items/artifacts/004-lib.sh)
- [005-plan.py](content/items/artifacts/005-plan.py)

The harness unpacks a patched Mooncake build only for workers that set MC_RDMA_WRITE_PREFER_DEST_NIC or MC_IB_TIMEOUT, that is the bundle's later scored 2p1d-mc variants. The startup diagnostics rated here ran the image's stock Mooncake 748af1a5 without it. The Wiki records that build's patch by its digest only, in [SOURCE.json](SOURCE.json). Its four commits on Mooncake 748af1a5 correspond to public upstream changes. The first makes the changes of kvcache-ai/Mooncake #4540 (merged as f470fa47) apart from those to `mooncake-transfer-engine/tests/CMakeLists.txt` and `mooncake-transfer-engine/tests/rdma_transport_submit_task_test.cpp`. The next two make the changes of the two commits of #4541 (merged as 87b2f53c). The last adds four `#include` lines that `rdma_transport.cpp` has at f470fa47.

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_002` | `source ${WIKI_PATH_002}` | [002-diag2n.sbatch](content/items/artifacts/002-diag2n.sbatch) (line 17) |
| `WIKI_PATH_004` | `R=${WIKI_PATH_004}` | [004-lib.sh](content/items/artifacts/004-lib.sh) (line 3) |
| `WIKI_PATH_005` | `LOCAL=${WIKI_PATH_005}` | [004-lib.sh](content/items/artifacts/004-lib.sh) (line 6) |
| `WIKI_PATH_006` | `MODEL_SRC=${WIKI_PATH_006}` | [004-lib.sh](content/items/artifacts/004-lib.sh) (line 7) |
| `WIKI_PATH_007` | `on "$1" "mkdir -p $LOCAL/models $LOCAL/hf_home $LOCAL/cache && bash ${WIKI_PATH_007} $MODEL_SRC $MODEL"` | [004-lib.sh](content/items/artifacts/004-lib.sh) (line 76) |

## Limitations

The historical transport must support the alternative notification path. Startup recovery alone does not qualify a score.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-points.jsonl](content/items/artifacts/001-points.jsonl)
- [002-diag2n.sbatch](content/items/artifacts/002-diag2n.sbatch)
- [003-diag2n-1p1d.sbatch](content/items/artifacts/003-diag2n-1p1d.sbatch)
- [004-lib.sh](content/items/artifacts/004-lib.sh)
- [005-plan.py](content/items/artifacts/005-plan.py)
