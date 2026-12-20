# GLM-5.2 gem registration budget

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 13 GLM-5.2 MI355X diagnostics on AMDGPU 6.16.13 and 6.19; KFD, GEM, peer-memory and DMA-BUF explicitly distinguished. Single-process probe, torch+Mooncake, and peer RDMA/GPU copy comparisons.

Original run identities: `repro-1113T0700`, `repro-gemfd-1113T0721`, `gem-preload2-1113T0754`, `rdma-bw-ab-1113T0802`, `rdma-bw-cross-1113T1054`.

## Results

The GEM BO path charged 40/150/200 GiB once (247.25/137.25/87.25 GiB remaining) on both tested drivers. Registering the BO DMA-BUF did not reduce remaining headroom. On 6.19 the 150/198 GiB GEM KV registrations succeeded; ordinary KFD/peer 150 GiB failed. On same-GPU/NIC tests RDMA throughput was unchanged within each node, 15.43–15.46 or 27.9–28.3 GB/s.

Comparison: Compare plain KFD allocation plus registration against GEM-backed BO with its own DMA-BUF, holding buffer size, NIC, source/dest devices and node constant.

Validation: The surviving reproduction reports include new stream/allocation success after registration, RDMA data verification across 1 GiB MR boundaries, imported GEM GPU read/write and per-run headroom. No throughput superiority claimed beyond memory correctness and unchanged measured bandwidth.

### Retained output and validation examples

- [003-gem-1113T0703.txt](content/items/artifacts/003-gem-1113T0703.txt)
- [004-gem-preload2-1113T0754.txt](content/items/artifacts/004-gem-preload2-1113T0754.txt)
- [005-rdma-bw-ab-1113T0802.txt](content/items/artifacts/005-rdma-bw-ab-1113T0802.txt)
- [006-rdma-bw-cross-1113T1054.txt](content/items/artifacts/006-rdma-bw-cross-1113T1054.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [007-kfd_pin_repro.py](content/items/artifacts/007-kfd_pin_repro.py)
- [008-mc_gem_test.py](content/items/artifacts/008-mc_gem_test.py)
- [009-gem_node.sh](content/items/artifacts/009-gem_node.sh)
- [010-repro_node.sh](content/items/artifacts/010-repro_node.sh)
- [011-mooncake-hip-gem-allocator-faae8dd4-backport.patch](content/items/artifacts/011-mooncake-hip-gem-allocator-faae8dd4-backport.patch)
- [012-sglang-amd-gem-pool-v0.5.22-image.diff](content/items/artifacts/012-sglang-amd-gem-pool-v0.5.22-image.diff)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `bash: line 1: 1543738 Segmentation fault      (core dumped) python3 ${WIKI_PATH_001} --role target --pool kfd --gib 150 --nic ionic_5 --sig ${WIKI_PATH_002` | [003-gem-1113T0703.txt](content/items/artifacts/003-gem-1113T0703.txt) (line 21) |
| `WIKI_PATH_002` | `KI_PATH_001} --role target --pool kfd --gib 150 --nic ionic_5 --sig ${WIKI_PATH_002} --tag smci355-ccs-node-001-p1-kfd-150-dmaoff1-pinfix0` | [003-gem-1113T0703.txt](content/items/artifacts/003-gem-1113T0703.txt) (line 21) |
| `WIKI_PATH_003` | `KI_PATH_001} --role target --pool kfd --gib 150 --nic ionic_7 --sig ${WIKI_PATH_003} --tag smci355-ccs-node-001-p3-kfd-150-dmaoff0-pinfix1` | [003-gem-1113T0703.txt](content/items/artifacts/003-gem-1113T0703.txt) (line 43) |
| `WIKI_PATH_004` | `KI_PATH_001} --role target --pool kfd --gib 150 --nic ionic_7 --sig ${WIKI_PATH_004} --tag smci355-ccs-node-002-p3-kfd-150-dmaoff0-pinfix1` | [003-gem-1113T0703.txt](content/items/artifacts/003-gem-1113T0703.txt) (line 91) |
| `WIKI_PATH_005` | `SO = os.environ["WIKI_PATH_005"]` | [008-mc_gem_test.py](content/items/artifacts/008-mc_gem_test.py) (line 33) |
| `WIKI_PATH_006` | `K=${WIKI_PATH_006}` | [009-gem_node.sh](content/items/artifacts/009-gem_node.sh) (line 7) |
| `WIKI_PATH_007` | `TAR=${WIKI_PATH_007}` | [009-gem_node.sh](content/items/artifacts/009-gem_node.sh) (line 9) |
| `WIKI_PATH_008` | `sig=$(mktemp -d ${WIKI_PATH_008})` | [009-gem_node.sh](content/items/artifacts/009-gem_node.sh) (line 45) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [003-gem-1113T0703.txt](content/items/artifacts/003-gem-1113T0703.txt)
- [004-gem-preload2-1113T0754.txt](content/items/artifacts/004-gem-preload2-1113T0754.txt)
- [005-rdma-bw-ab-1113T0802.txt](content/items/artifacts/005-rdma-bw-ab-1113T0802.txt)
- [006-rdma-bw-cross-1113T1054.txt](content/items/artifacts/006-rdma-bw-cross-1113T1054.txt)
- [007-kfd_pin_repro.py](content/items/artifacts/007-kfd_pin_repro.py)
- [008-mc_gem_test.py](content/items/artifacts/008-mc_gem_test.py)
- [009-gem_node.sh](content/items/artifacts/009-gem_node.sh)
- [010-repro_node.sh](content/items/artifacts/010-repro_node.sh)
- [011-mooncake-hip-gem-allocator-faae8dd4-backport.patch](content/items/artifacts/011-mooncake-hip-gem-allocator-faae8dd4-backport.patch)
- [012-sglang-amd-gem-pool-v0.5.22-image.diff](content/items/artifacts/012-sglang-amd-gem-pool-v0.5.22-image.diff)
