# GLM-5.2 SGLang Mooncake ionic verbs provider ABI and RDMA activation

**Tags** `agent_sys_type:handoff` `attention:dsa` `bottleneck:kv-transfer` `engine:sglang` `evidence:e2e-unverified` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `main_propose:analysis` `model:glm-5-2` `moe:routed` `scope:di` `stage:kv`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/rdma-mooncake/README.md).

## Purpose

Confirm the verbs provider actually activates RDMA.

## Run and environment

November 16 GLM-5.2 SGLang MI355X reproduction, stock image and GEM-backed allocation. Specific loopback microbench and active transport validation.

Original run identities: `11-16 Mooncake TCP/RDMA loopback`, `pd-repro-cluster-a-20261116`.

## Results

A Mooncake transport sweep initially touched TCP, not RDMA: the mounted host ionic provider required GLIBC_2.38 while the container had 2.35 and HCA discovery returned zero. Using the image's own provider (libionic 54.0-187) restored HCA discovery. Same-node Mooncake RDMA writes into a GEM target (GPU1 to GPU5 through ionic_5) then ran at 12.9–29.1 GB/s for 64 MiB transfers (28.8–29.1 GB/s for 19 of 20 buffers) and 14.8–15.5 GB/s for 64 KiB transfers. On TCP before the fix, large GEM-to-GEM writes (GPU0 to GPU4) ran at 2.2–3.8 GB/s and large host-to-GEM writes at 2.9–3.8 GB/s across the NIC and knob sweeps. A separate cluster had the reverse ABI mismatch.

Comparison: Host-injected provider failing dlopen (Mooncake on TCP: per-NIC host-to-GEM GPU4 and GEM-to-GEM GPU0 to GPU4 writes, knob sweep and size scaling) versus the image's own provider (Mooncake on RDMA: GEM GPU1 to GPU5 writes through ionic_5 over 20 buffers). The GPU pairs differ between the two sweeps; compare provider discovery, active transport and the order of magnitude of loopback bandwidth.

Validation: Surviving output includes ibverbs/glibc diagnosis, explicit Found 1 HCAs under RDMA, TCP and RDMA transfer data, and deployment patch. Claims limited to transport visibility and functional bandwidth, not isolated serving gain.

### Retained output and validation examples

- [001-ibverbs-glibc-node-001.txt](content/items/artifacts/001-ibverbs-glibc-node-001.txt)
- [002-mooncake-loopback-TCP-node-001.txt](content/items/artifacts/002-mooncake-loopback-TCP-node-001.txt)
- [003-mooncake-loopback-RDMA-node-001.txt](content/items/artifacts/003-mooncake-loopback-RDMA-node-001.txt)
- [004-ib_write_bw-loopback-node-001.txt](content/items/artifacts/004-ib_write_bw-loopback-node-001.txt)
- [006-diag-node-002-vm-nic.txt](content/items/artifacts/006-diag-node-002-vm-nic.txt)

## Reproduction

Compare provider and container GLIBC requirements, enumerate HCAs from the container, then check the active transport on the same GEM loopback target.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [005-kit-no-host-libionic.diff](content/items/artifacts/005-kit-no-host-libionic.diff)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `/dev/mapper/nvme_vg-nvme_lv 28T 9.3T 19T 34% ${WIKI_PATH_001}` | [006-diag-node-002-vm-nic.txt](content/items/artifacts/006-diag-node-002-vm-nic.txt) (line 3) |
| `WIKI_PATH_002` | `${WIKI_PATH_002} write: 2147483648 bytes (2.1 GB, 2.0 GiB) copied, 0.0908652 s, 23.6` | [006-diag-node-002-vm-nic.txt](content/items/artifacts/006-diag-node-002-vm-nic.txt) (line 21) |
| `WIKI_PATH_003` | `systemd-1 ${WIKI_PATH_003} autofs rw,relatime,fd=79,pgrp=0,timeout=0,minproto=5,maxproto=5,dire` | [006-diag-node-002-vm-nic.txt](content/items/artifacts/006-diag-node-002-vm-nic.txt) (line 17) |
| `WIKI_PATH_004` | `192.0.2.1:${WIKI_PATH_004} ${WIKI_PATH_003} nfs rw,relatime,vers=3,rsize=1048576,wsize=1048576,` | [006-diag-node-002-vm-nic.txt](content/items/artifacts/006-diag-node-002-vm-nic.txt) (line 18) |

## Limitations

A functioning transfer can silently use TCP. The other tested image had the reverse ABI mismatch.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-ibverbs-glibc-node-001.txt](content/items/artifacts/001-ibverbs-glibc-node-001.txt)
- [002-mooncake-loopback-TCP-node-001.txt](content/items/artifacts/002-mooncake-loopback-TCP-node-001.txt)
- [003-mooncake-loopback-RDMA-node-001.txt](content/items/artifacts/003-mooncake-loopback-RDMA-node-001.txt)
- [004-ib_write_bw-loopback-node-001.txt](content/items/artifacts/004-ib_write_bw-loopback-node-001.txt)
- [005-kit-no-host-libionic.diff](content/items/artifacts/005-kit-no-host-libionic.diff)
- [006-diag-node-002-vm-nic.txt](content/items/artifacts/006-diag-node-002-vm-nic.txt)
