# Diagnose Mooncake RDMA and GEM registration

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:analysis` `stage:kv` `method:rdma` `method:gem` `method:mooncake` `bottleneck:kv-transfer` `bottleneck:capacity` `role:diagnostic`

## Purpose

Distinguish a wire or GID fault from GPU memory registration or headroom loss. Identify the actual allocator, transfer protocol and rail in the engine image.

## Inputs and prerequisites

Authorized matching nodes and engine containers, device and provider access, a fresh shared run ID, and device-to-rail/GID mapping per rank. GPU validation requires a real capable GPU and fabric.

## Procedure

Follow the [RDMA procedure](../../utils/rdma.md). Compare the A/B/C capability detector on every node and coordinated host RDMA, automatic GID, TCP and device-buffer READ/WRITE arms. Isolate each disputed rail and check matching byte counter windows.

## Outputs and validation

Produce the [diagnostic observation report](../diagnostic-observations.md)
with the engine image and path/allocator/registration choices, peer and
rank mapping, and actual capability evidence. Record the per-directed
pair READ/WRITE tests, expected and verified bytes, completion and
error/retry status, memory type, rates, and matching physical TX/RX
counter windows. Distinguish a host test from GPU memory transfer and
allocator headroom measurements. Keep unavailable variants and
participants explicit. Record separately the effective transport in
the serving benchmark and whether its measured interval matches the
fabric test. This supplies evidence for the Graph's candidate causes.

## Examples and handoffs

- [GLM-5.2 P8D8 GEM KV allocator](../../handoffs/glm-5-2/glm52-p8d8-gem-kv/README.md). Includes an archive check and a compatible one-GPU registration probe.
- [Historical RDMA tool bundle](../../handoffs/glm-5-2/misc/README.md). Retained rail counters and diagnostic practices.

Additional historical reference Handoffs demonstrate related executed
operations and recorded comparisons. Their original Task identity and
measurement limits remain in the source evidence.

- [Cross-rank transfer failures: dest-local rail, dest-pinned HCA, MC_IB_TIMEOUT=18](../../handoffs/glm-5-2/cross-rank-fix/README.md)
- [Same-rail NIC pinning on rail-isolated fabrics](../../handoffs/glm-5-2/rail-pinning/README.md)
- [Same-node KV over HIP IPC/XGMI and its unexplained slowness](../../handoffs/glm-5-2/same-node-hip-ipc/README.md)

## Similar tasks

[Queue residence diagnosis](../queue-residence/README.md) localizes the apparent KV delay before attributing it to the wire.

## Related tasks

[Serving smoke](../serving-smoke/README.md) checks the router after a transport change. Use strict serving tests for promotion.

## References

[Preflight CLI and capability modes](../../utils/rdma.md) · [Infera preflight API](https://rocm.docs.amd.com/projects/infera/en/latest/reference/preflight.html).
