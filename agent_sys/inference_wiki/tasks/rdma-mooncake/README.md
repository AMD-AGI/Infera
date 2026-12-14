# Diagnose Mooncake RDMA and GEM registration

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:analysis` `stage:kv` `method:rdma` `method:gem` `method:mooncake` `bottleneck:kv-transfer` `bottleneck:capacity`

## Purpose

Distinguish a wire or GID fault from GPU memory registration or headroom loss. Identify the actual allocator, transfer protocol and rail in the engine image.

## Inputs and prerequisites

Authorized matching nodes and engine containers, device and provider access, a fresh shared run ID, and device-to-rail/GID mapping per rank. GPU validation requires a real capable GPU and fabric.

## Procedure

Follow the [RDMA procedure](../../tools/rdma.md). Compare the A/B/C capability detector on every node and coordinated host RDMA, automatic GID, TCP and device-buffer READ/WRITE arms. Isolate each disputed rail and check matching byte counter windows.

## Outputs and validation

Report controlled attempts, verified bytes, GID/device choices, missing participants or variants, and which allocator was proved. Capability and host tests leave actual GPU transfer open.

## Examples and handoffs

- [GLM-5.2 P8D8 GEM KV allocator](../../handoffs/glm52-p8d8-gem-kv/README.md). Includes an archive check and a compatible one-GPU registration probe.
- [Historical RDMA tool bundle](../../handoffs/tools/README.md). Retained rail counters and diagnostic practices.

## Similar tasks

[Queue residence diagnosis](../queue-residence/README.md) localizes the apparent KV delay before attributing it to the wire.

## Related tasks

[Serving smoke](../serving-smoke/README.md) checks the router after a transport change. Use strict serving tests for promotion.

## References

[Preflight CLI and capability modes](../../tools/rdma.md) · [Infera preflight API](https://rocm.docs.amd.com/projects/infera/en/latest/reference/preflight.html).
