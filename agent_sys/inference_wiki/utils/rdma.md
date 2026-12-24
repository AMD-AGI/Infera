# Diagnose RDMA paths and Mooncake KV registration

Implementation reference for the [RDMA and GEM Task](../tasks/rdma-mooncake/README.md).

Record three choices separately for each prefill/decode pair. The transport
carries the bytes (cross-node RDMA, same-node RDMA loopback, same-node HIP
IPC, or TCP). The allocator supplies VRAM (ordinary HIP allocation or a GEM
buffer object). The registration path exposes that memory to verbs
(peer memory or DMA-BUF). Record the chosen device and rail at both ends.
The connector settings, the transports an engine installs, and the one
actually used for an operation can differ. [Mooncake transfer engine](https://kvcache-ai.github.io/Mooncake/design/transfer-engine/) · [Supported protocols](https://kvcache-ai.github.io/Mooncake/getting_started/supported-protocols.html)

## Inspect what each node and engine image can support

On every participating node, inspect the exact engine container, including
GPU device access, `/dev/infiniband`, network namespace and memlock. For
ionic devices check that the container's verbs provider matches the host
kernel driver ABI. Keep the engine image entrypoint and its supported
host-provider mount. Record the GPU and NIC PCI functions, NUMA locality,
port state, GID index and type, link rate and the expected rail-to-peer
mapping. Names like `ionic_0` have no general meaning outside the measured
mapping. Use `ibv_devices`, `ibv_devinfo -d "$HCA" -v` and `rdma link show`
where the image provides them. Check the real kernel, NIC capability and
Mooncake build on both legs. [Infera fabric preflight](https://rocm.docs.amd.com/projects/infera/en/latest/reference/preflight.html) · [Historical rail mapping and byte checks](../handoffs/_pd-archive/assets/handbook/handoffs/tools/README.md#rdma-preflight-tools---rdma-preflight-and-rca-tools)

Use the [Mooncake mode detector](../../../infera/tools/preflight/mooncake_mode.py)
in each engine container. Give each rank a separate output directory on
the task's artifact filesystem.

```bash
python3 -m infera.tools.preflight.mooncake_mode --emit table,json \
  --out-dir "$ARTIFACT_ROOT/mooncake-mode-rank-$NODE_RANK"
```

The detector reports candidate A (peer-memory verbs registration), B
(DMA-BUF on the ODP-capable rails its policy selects), and C (capped
DMA-BUF candidate subject to kernel P2PDMA and image checks). Exit 2 means
that its policy finds no full-KV A/B candidate. It is a capability and
configuration probe. Treat missing image symbols, provider tools or ODP
data as things to verify. Use the live transfer and allocator checks below
to check reachability, GEM activation and driver accounting. Verify the
active flags in the pinned connector and Mooncake
source before applying them. In particular, the historical HIP-disable
flag names vary across the builds in the archive.

## Test host memory and device memory separately

1. Use Infera Preflight `--netperf` for the host-memory RoCE matrix when
   `ib_write_bw` is installed. Inspect both directions. If the tool is
   absent, record the matrix as skipped and use `ibv_devices` to check
   verbs visibility separately.
2. Use `--mooncake` inside every engine container to compare the
   configured host-memory `rdma` row, the `rdma-default` control on the
   same HCA with automatic GID, the host-memory `tcp` control, and `rdma-gpuN` rows for
   device memory. Read each row's operation, memory location, selected
   device when reported, completion, speed and `verified` verdict.
   Passing the CPU baseline alone leaves VRAM registration and transfer
   unverified. A supported production path must complete with byte
   verification in every direction and on every rail and GPU pairing
   the deployment uses.
3. Run READ and WRITE separately. WRITE matches the push path of the
   historical PD connector. Pin the rail on both ends for an isolated
   test and use automatic GID as a separate arm on the same HCA. For a wider matrix, record every
   directed rank-to-rail pairing required by the deployment, including
   fan-out on asymmetric layouts. Take matching before/after physical
   counter snapshots on both nodes. Read RX and TX byte deltas together
   with completion and retry/error counters. Registration success or an
   active port alone cannot establish data movement.

For example, on both authorized nodes run this inside the intended
engine container at the same time with rank 0 or 1, a distinct node name,
and the same fresh run ID and shared output path. Choose each node's
`HCA` from the expected reachable rail pair and verify its local
`GID_INDEX`. Explicitly pinned indices can differ between nodes. Omit the
override on every rank for automatic selection. `MC_GID_INDEX` applies to
each process. The effective HCA set intersects the visible devices with
both `INFERA_PREFLIGHT_RDMA_DEVICE` and the inherited `MC_TE_FILTERS`
allow-lists when set. Use the actual deployment's rail map and exclude
management or unavailable devices from its allow-list. For unscoped runs,
both CPU RDMA controls use the first HCA in sorted order. Automatic GPU
selection requires the same routable RoCE v2 GID index and address family
on every selected HCA across all ranks. If unavailable, the report retains the
host and TCP controls that can run and identifies the blocked variants and
ranks. Use separate single-HCA runs to test rails with different indices.
An explicit GID override needs to be valid on each HCA allowed for that run.

The shared plan requires readiness from every rank and uses one common
schedule. An incomplete rendezvous starts no transfer workers. Use a new
run ID for retries and for the separate READ control (`read` with the same
device and GID settings).

```bash
SLURM_PROCID="$NODE_RANK" SLURM_NNODES=2 PREFLIGHT_HOST="$NODE_NAME" \
  INFERA_PREFLIGHT_RUN_ID="$PROBE_ID" \
  INFERA_PREFLIGHT_RDMA_DEVICE="$HCA" \
  INFERA_PREFLIGHT_GID_INDEX="$GID_INDEX" \
  INFERA_PREFLIGHT_MOONCAKE_OPCODE=write \
  python3 -m infera.tools.preflight --mooncake \
    --dump-path "$ARTIFACT_ROOT/$PROBE_ID"
```

See the [preflight implementation](../../../infera/tools/preflight/network/mooncakeperf.py),
[official READ and WRITE setup](https://rocm.docs.amd.com/projects/infera/en/latest/reference/preflight.html#mooncake-read-and-write-validation),
and [ionic counter snapshot](../handoffs/_pd-archive/assets/handbook/handoffs/tools/items/code/rdmactr.sh).
The archived snapshot script has an explicit four-device list. Match the
list to the deployment before using it on a wider topology. Sample the
same scored interval on both nodes and keep cumulative counters and
units distinct from deltas.

## Select the next discriminator

| Observed result | What to compare next |
| --- | --- |
| No visible verbs devices in the engine container | Inspect host enumeration versus container devices and provider ABI. A missing `ib_write_bw` binary is a different failure from absent verbs devices. |
| Pinned host RDMA and TCP pass, automatic GID fails on the same HCA | Compare GID types and routability on both ends and check the engine's effective GID. Inspect the reported failure instead of assuming the automatic GID is link-local. |
| Host RDMA passes, GPU transfer fails or fails byte verification | Check GPU-local provider support, kernel P2PDMA and address type. Compare ordinary HIP with and without the supported peer-memory path, or compare GEM DMA-BUF when the image supports it. |
| GPU registration succeeds but later stream creation or a small allocation fails | Measure physical VRAM separately from the HIP free/allocatable budget. Use a small controlled registration test to check for double charging before asking for a larger KV pool. |
| Byte test passes, but the real deployment is slow | Check which transport and rails actually moved bytes and whether capture aligns with the scoring window. Correlate queue, pack, enqueue, transfer completion and poll spans before assigning the time to the wire. |

Use the [Graph](../README.md#find-candidate-solutions) to retrieve cause-specific
relationships supported by these measurements, including queue-versus-wire
and VRAM-accounting comparisons.

## Reuse the GEM evidence within its hardware boundary

- **Historical cross-node SGLang P8D8.** The retained GLM-5.2 bundle
  includes a CPU archive verifier and a one-GPU HIP registration probe.
  At the reported 150 GiB pressure point, the KFD arm lost further
  allocatable headroom and failed stream creation. GEM preserved roughly
  137 GiB and passed the small allocation check. The separate serving
  record confirms movement on all eight rails in its sampled interval.
  This reproduces the accounting mechanism and preserves the serving
  measurements. Exact deployment replay depends on the historical
  image and fabric. [Archived verifier, probe and replay boundary](../handoffs/glm-5-2/glm52-p8d8-gem-kv/content/REPRODUCE.md)
- **Runnable same-node vLLM P4D4.** The public kit uses same-rail RDMA
  loopback and has an independent node check for GIDs, peer memory and
  its `GEM` selection. Its published validation used amdgpu 6.16.13 with
  peer memory (`GEM=0`). The same kit documents when it selects its
  GEM-backed DMA-BUF path. Treat this as a comparison of registration
  options for that engine and platform. [Public kit and KV registration table](../../../examples/vllm_p4d4_glm5.2/README.md#kv-registration-gem)

After proving the transport and the chosen allocator, use the quick
[serving smoke](../workflows/reference/validation.md) for routine tuning. Repeat the
matching transfer checks when a candidate changes transport, memory
registration or rail ownership, then qualify the exact selected stack at
the next milestone.
