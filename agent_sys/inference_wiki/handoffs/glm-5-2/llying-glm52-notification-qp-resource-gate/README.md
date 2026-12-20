# GLM-5.2 notification qp resource gate

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

SGLang historical snapshot 11-21 with Mooncake 748af1a5-based changes. This is the SGLang counterpart of mixed-era PR23-KV49; vLLM evidence is separately audited by peer agent.

Original run identities: `diag-2p1d-asis`, `diag-2p1d-n0`, `diag-1p1d-asis`, `diag-1p1d-n0`.

## Results

On the historical SGLang experiment, 2P1D original startup exited with 618 notification-QP initialization errors, 626 ERR_MEMORY and 606 QP transition failures on decode; the same pair with MC_RDMA_NOTIFY_ENABLED=0 reported zero for all three and healthy startup. 1P1D original was also unable to register the worker, at 968/976/956, and the notify-disabled arm was healthy on its observed pair.

Comparison: 2P1D same-node-pair startup diagnostic, same recipe except notification QP enablement. 1P1D corroboration used a different node pair and is not an isolated paired comparison.

Validation: The persisted points.jsonl records success/failure, per-role errors and Found 8 HCAs. Source code path confirms SGLang PD notifications through ZMQ. Claim is startup/transport functionality, not throughput or a general recommendation for consumers of Mooncake notification APIs.

### Retained output and validation examples

- [001-points.jsonl](content/items/artifacts/001-points.jsonl)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [002-diag2n.sbatch](content/items/artifacts/002-diag2n.sbatch)
- [003-diag2n-1p1d.sbatch](content/items/artifacts/003-diag2n-1p1d.sbatch)
- [004-lib.sh](content/items/artifacts/004-lib.sh)
- [005-plan.py](content/items/artifacts/005-plan.py)
- [006-mooncake-748af1a5-4540-4541.patch](content/items/artifacts/006-mooncake-748af1a5-4540-4541.patch)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `#SBATCH -o ${WIKI_PATH_001}` | [002-diag2n.sbatch](content/items/artifacts/002-diag2n.sbatch) (line 11) |
| `WIKI_PATH_002` | `source ${WIKI_PATH_002}` | [002-diag2n.sbatch](content/items/artifacts/002-diag2n.sbatch) (line 17) |
| `WIKI_PATH_003` | `#SBATCH -o ${WIKI_PATH_003}` | [003-diag2n-1p1d.sbatch](content/items/artifacts/003-diag2n-1p1d.sbatch) (line 11) |
| `WIKI_PATH_004` | `R=${WIKI_PATH_004}` | [004-lib.sh](content/items/artifacts/004-lib.sh) (line 3) |
| `WIKI_PATH_005` | `LOCAL=${WIKI_PATH_005}` | [004-lib.sh](content/items/artifacts/004-lib.sh) (line 6) |
| `WIKI_PATH_006` | `MODEL_SRC=${WIKI_PATH_006}` | [004-lib.sh](content/items/artifacts/004-lib.sh) (line 7) |
| `WIKI_PATH_007` | `on "$1" "mkdir -p $LOCAL/models $LOCAL/hf_home $LOCAL/cache && bash ${WIKI_PATH_007} $MODEL_SRC $MODEL"` | [004-lib.sh](content/items/artifacts/004-lib.sh) (line 76) |
| `WIKI_PATH_008` | `, required=True, help="node-local directory mounted as the recipe's ${WIKI_PATH_008}")` | [005-plan.py](content/items/artifacts/005-plan.py) (line 102) |
| `WIKI_PATH_009` | `if dst == HOST_LIBIONIC or dst == os.environ["WIKI_PATH_009"]:` | [005-plan.py](content/items/artifacts/005-plan.py) (line 131) |
| `WIKI_PATH_010` | `["/usr/local/bin/etcd", "--data-dir", "{os.environ['WIKI_PATH_010']}", "--listen-client-urls", f"http://0.0.0.0:{etcd_port}",` | [005-plan.py](content/items/artifacts/005-plan.py) (line 151) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-points.jsonl](content/items/artifacts/001-points.jsonl)
- [002-diag2n.sbatch](content/items/artifacts/002-diag2n.sbatch)
- [003-diag2n-1p1d.sbatch](content/items/artifacts/003-diag2n-1p1d.sbatch)
- [004-lib.sh](content/items/artifacts/004-lib.sh)
- [005-plan.py](content/items/artifacts/005-plan.py)
- [006-mooncake-748af1a5-4540-4541.patch](content/items/artifacts/006-mooncake-748af1a5-4540-4541.patch)
