# GLM-5.2 SGLang GPU memory charging across GEM, KFD and DMA-BUF registration

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:capacity` `engine:sglang` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Check GPU memory charging across registration paths.

## Run and environment

November 13 GLM-5.2 MI355X diagnostics on AMDGPU 6.16.13 and 6.19; KFD, GEM, peer-memory and DMA-BUF explicitly distinguished. Single-process probe, torch+Mooncake, and peer RDMA/GPU copy comparisons.

Original run identities: `repro-1113T0700`, `repro-gemfd-1113T0721`, `gem-preload2-1113T0754`, `rdma-bw-ab-1113T0802`, `rdma-bw-cross-1113T1054`, `GEM-KV PP8 C208 score c208-1113T0837`.

## Results

The GEM BO path charged 40/150/200 GiB once (247.25/137.25/87.25 GiB remaining) on both tested drivers. Registering the BO DMA-BUF did not reduce remaining headroom. On 6.19 the 150/198 GiB GEM KV registrations succeeded; ordinary KFD/peer 150 GiB failed. On same-GPU/NIC tests RDMA throughput was unchanged within each node, 15.43–15.46 or 27.9–28.3 GB/s.

Comparison: Compare plain KFD allocation plus registration against GEM-backed BO with its own DMA-BUF, holding buffer size, NIC, source/dest devices and node constant.

Validation: The surviving reproduction reports include new stream/allocation success after registration, RDMA data verification across 1 GiB MR boundaries, imported GEM GPU read/write and per-run headroom. No throughput superiority claimed beyond memory correctness and unchanged measured bandwidth; the same document's GEM-KV serving score was flat in throughput across node pairs, with TTFT p50 about 60% higher and the cause unresolved.

### Retained output and validation examples

- [003-gem-1113T0703.txt](content/items/artifacts/003-gem-1113T0703.txt)
- [004-gem-preload2-1113T0754.txt](content/items/artifacts/004-gem-preload2-1113T0754.txt)
- [005-rdma-bw-ab-1113T0802.txt](content/items/artifacts/005-rdma-bw-ab-1113T0802.txt)
- [006-rdma-bw-cross-1113T1054.txt](content/items/artifacts/006-rdma-bw-cross-1113T1054.txt)

## Reproduction

Read remaining memory before and after BO registration at 40, 150 and 200 GiB by driver. Distinguish GEM DMA-BUF from ordinary KFD and peer memory. Compare bandwidth only on the same GPU and NIC.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [glm52-p8d8-gem-kv/kfd_pin_repro.py](../glm52-p8d8-gem-kv/content/items/code/kfd_pin_repro.py)
- [008-mc_gem_test.py](content/items/artifacts/008-mc_gem_test.py)
- [009-gem_node.sh](content/items/artifacts/009-gem_node.sh)
- [010-repro_node.sh](content/items/artifacts/010-repro_node.sh)
- [011-mooncake-hip-gem-allocator-faae8dd4-backport.patch](content/items/artifacts/011-mooncake-hip-gem-allocator-faae8dd4-backport.patch)
- [012-sglang-amd-gem-pool-v0.5.22-image.diff](content/items/artifacts/012-sglang-amd-gem-pool-v0.5.22-image.diff)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `bash: line 1: 1543738 Segmentation fault (core dumped) python3 ${WIKI_PATH_001} --role target --pool kfd --gib 150 --nic ionic_5 --sig /tmp/contributor-gem.DRo7 --tag node-001-p1-kfd-150-dmaoff1-pinfix0` | [003-gem-1113T0703.txt](content/items/artifacts/003-gem-1113T0703.txt) (line 21) |
| `WIKI_PATH_005` | `SO = os.environ["WIKI_PATH_005"]` | [008-mc_gem_test.py](content/items/artifacts/008-mc_gem_test.py) (line 33) |
| `WIKI_PATH_006` | `K=${WIKI_PATH_006}` | [009-gem_node.sh](content/items/artifacts/009-gem_node.sh) (line 7) |
| `WIKI_PATH_007` | `TAR=${WIKI_PATH_007}` | [009-gem_node.sh](content/items/artifacts/009-gem_node.sh) (line 9) |

## Limitations

Registration success and loaded transfer speed are different outcomes. Nodes in this set had different bandwidth ceilings. The same document's GEM-KV serving score (1P1D PP8, C208, 3,600 s) held throughput (56,298 vs 56,593 tok/s/GPU, different node pairs) but TTFT p50 rose about 60% (7.50 to 12.01 s), p90 from 14.47 to 30.33 s and E2E p90 about 23% (40.5 to 49.8 s), with the cause unresolved in the source; a later study names the GEM pointer device-0 report as the likely cause. Apply the device-identity correction (mooncake-gem-device-identity) before serving with GEM KV.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [003-gem-1113T0703.txt](content/items/artifacts/003-gem-1113T0703.txt)
- [004-gem-preload2-1113T0754.txt](content/items/artifacts/004-gem-preload2-1113T0754.txt)
- [005-rdma-bw-ab-1113T0802.txt](content/items/artifacts/005-rdma-bw-ab-1113T0802.txt)
- [006-rdma-bw-cross-1113T1054.txt](content/items/artifacts/006-rdma-bw-cross-1113T1054.txt)
- [glm52-p8d8-gem-kv/kfd_pin_repro.py](../glm52-p8d8-gem-kv/content/items/code/kfd_pin_repro.py)
- [008-mc_gem_test.py](content/items/artifacts/008-mc_gem_test.py)
- [009-gem_node.sh](content/items/artifacts/009-gem_node.sh)
- [010-repro_node.sh](content/items/artifacts/010-repro_node.sh)
- [011-mooncake-hip-gem-allocator-faae8dd4-backport.patch](content/items/artifacts/011-mooncake-hip-gem-allocator-faae8dd4-backport.patch)
- [012-sglang-amd-gem-pool-v0.5.22-image.diff](content/items/artifacts/012-sglang-amd-gem-pool-v0.5.22-image.diff)
