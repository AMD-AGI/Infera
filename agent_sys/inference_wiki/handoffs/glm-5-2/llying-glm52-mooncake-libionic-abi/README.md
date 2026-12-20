# GLM-5.2 mooncake libionic abi

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:historical` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `precision:mxfp4` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Preserve the executed comparison or diagnostic from the original glm-5-2 experiment collection by llying.

## Run and environment

November 16 GLM-5.2 SGLang MI355X reproduction, stock image and GEM-backed allocation. Specific loopback microbench and active transport validation.

Original run identities: `11-16 Mooncake TCP/RDMA loopback`, `pd-repro-crusoe-20261116`.

## Results

A Mooncake transport sweep initially touched TCP, not RDMA: the mounted host ionic provider required GLIBC_2.38 while the container had 2.35 and HCA discovery returned zero. Using the image-compatible provider restored HCA discovery and ~29 GB/s same-node RDMA writes on the measured GEM target, versus TCP host-to-GEM large-transfer 2.9–3.8 GB/s. A separate cluster had the reverse ABI mismatch.

Comparison: Same source/dest NIC and GEM target with host-injected provider failing dlopen versus compatible image provider; compare provider discovery, active transport and measured loopback bandwidth.

Validation: Surviving output includes ibverbs/glibc diagnosis, explicit Found 1 HCAs under RDMA, TCP and RDMA transfer data, and deployment patch. Claims limited to transport visibility and functional bandwidth, not isolated serving gain.

### Retained output and validation examples

- [001-ibverbs-glibc-node-001.txt](content/items/artifacts/001-ibverbs-glibc-node-001.txt)
- [002-mooncake-loopback-TCP-node-001.txt](content/items/artifacts/002-mooncake-loopback-TCP-node-001.txt)
- [003-mooncake-loopback-RDMA-node-001.txt](content/items/artifacts/003-mooncake-loopback-RDMA-node-001.txt)
- [004-ib_write_bw-loopback-node-001.txt](content/items/artifacts/004-ib_write_bw-loopback-node-001.txt)
- [006-diag-node-002-vm-nic.txt](content/items/artifacts/006-diag-node-002-vm-nic.txt)

## Reproduction

Recover the matching image, engine revision, model checkpoint, hardware and workload identified by the source record. Inspect the preserved launch, configuration, patch and result assets in the evidence manifest. Resolve each `WIKI_PATH_*` placeholder to its original role in your isolated workspace, map the anonymized endpoints to the approved allocation, and supply credential variables through your local environment. Use the producing task to repeat the stated comparison and applicable correctness checks.

The public artifact list below identifies the actual retained commands and data. The source manifest retains the pinned revision and digests for all referenced original files. Static artifacts can be inspected on CPU; a new serving or device measurement requires its stated runtime.

### Retained execution inputs

- [005-kit-no-host-libionic.diff](content/items/artifacts/005-kit-no-host-libionic.diff)

### Portable path inputs

The path aliases below are local to this Handoff. Resolve each alias from the recorded use, using the approved model, dataset, source checkout, container mount or task artifact directory. Export environment-backed aliases for the retained scripts, and substitute them in archived text commands before running. Set writable and remote scratch locations to the mission's dedicated artifact directory.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `/dev/mapper/nvme_vg-nvme_lv   28T  9.3T   19T  34% ${WIKI_PATH_001}` | [006-diag-node-002-vm-nic.txt](content/items/artifacts/006-diag-node-002-vm-nic.txt) (line 3) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} write: 2147483648 bytes (2.1 GB, 2.0 GiB) copied, 0.0908652 s, 23.6 GB/s` | [006-diag-node-002-vm-nic.txt](content/items/artifacts/006-diag-node-002-vm-nic.txt) (line 21) |

## Limitations

Qualified source execution and its necessary controls, within the original measured boundary.

The historical record preserves the validation and measured boundary actually reported by its producer. The current Wiki does not claim a fresh GPU rerun.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-ibverbs-glibc-node-001.txt](content/items/artifacts/001-ibverbs-glibc-node-001.txt)
- [002-mooncake-loopback-TCP-node-001.txt](content/items/artifacts/002-mooncake-loopback-TCP-node-001.txt)
- [003-mooncake-loopback-RDMA-node-001.txt](content/items/artifacts/003-mooncake-loopback-RDMA-node-001.txt)
- [004-ib_write_bw-loopback-node-001.txt](content/items/artifacts/004-ib_write_bw-loopback-node-001.txt)
- [005-kit-no-host-libionic.diff](content/items/artifacts/005-kit-no-host-libionic.diff)
- [006-diag-node-002-vm-nic.txt](content/items/artifacts/006-diag-node-002-vm-nic.txt)
