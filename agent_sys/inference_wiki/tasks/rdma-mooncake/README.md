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





- [Validated receiver and rail mapping for cross-rank RDMA](../../handoffs/glm-5-2/cross-rank-fix/README.md)
- [GLM-5.2 P8D8 GEM-backed KV and RDMA accounting](../../handoffs/glm-5-2/glm52-p8d8-gem-kv/README.md)
- [Miscellaneous diagnostics and instrumentation](../../handoffs/glm-5-2/misc/README.md)
- [Same-rail NIC pinning on rail-isolated fabrics](../../handoffs/glm-5-2/rail-pinning/README.md)
- [Same-node KV over HIP IPC/XGMI and its unexplained slowness](../../handoffs/glm-5-2/same-node-hip-ipc/README.md)

### Original expert experiment examples

- [GLM-5.2 vLLM driver619 gem registration](../../handoffs/glm-5-2/llying-glm-vllm-driver619-gem-registration/README.md)
- [GLM-5.2 vLLM gem vmm device copy](../../handoffs/glm-5-2/llying-glm-vllm-gem-vmm-device-copy/README.md)
- [GLM-5.2 vLLM mooncake notify qp workaround](../../handoffs/glm-5-2/llying-glm-vllm-mooncake-notify-qp-workaround/README.md)
- [GLM-5.2 destination hca pinned matrix](../../handoffs/glm-5-2/llying-glm52-destination-hca-pinned-matrix/README.md)
- [GLM-5.2 gem pointer rail identity](../../handoffs/glm-5-2/llying-glm52-gem-pointer-rail-identity/README.md)
- [GLM-5.2 gem registration budget](../../handoffs/glm-5-2/llying-glm52-gem-registration-budget/README.md)
- [GLM-5.2 hca rail conservation rca](../../handoffs/glm-5-2/llying-glm52-hca-rail-conservation-rca/README.md)
- [GLM-5.2 mooncake libionic abi](../../handoffs/glm-5-2/llying-glm52-mooncake-libionic-abi/README.md)
- [GLM-5.2 same-node RDMA loopback](../../handoffs/glm-5-2/llying-glm52-mooncake-same-node-rdma-loopback/README.md)
- [GLM-5.2 notification qp resource gate](../../handoffs/glm-5-2/llying-glm52-notification-qp-resource-gate/README.md)

## Similar tasks

[Queue residence diagnosis](../queue-residence/README.md) localizes the apparent KV delay before attributing it to the wire.

## Related tasks

[Serving smoke](../serving-smoke/README.md) checks the router after a transport change. Use strict serving tests for promotion.

## References

[Preflight CLI and capability modes](../../utils/rdma.md) · [Infera preflight API](https://rocm.docs.amd.com/projects/infera/en/latest/reference/preflight.html).
### Use paired physical counters and allocation probes

For an intermittent transfer failure, pin both worker/device placements and
the real provider, route and HCA/GID identifiers. Collect sender transmitted
frames, receiver MAC received frames and receiver RDMA accepted frames over
the same event interval on each rail. Correlate per-rail counter deltas with
the specific transfer attempt and its error class. Repeat the mapping with
a same-NUMA or known-good control. An observed receiver-side deficit
localizes the affected layer only within the measured interval; preserve
counter resets, background traffic, missing rails and remaining ACK errors.

For a registration or host allocation problem, run the exact pinned
allocator and transport probes at a bounded supported allocation size.
Compare actual registered bytes, provider limits, GPU device identity,
GTT/KFD userptr accounting, NUMA residency and successful data readback.
When investigating stalls, align KFD queue-eviction intervals with host page
migration/compaction and serving timestamps, using event start time when
the log records completion and duration. Keep a comparable random or quiet
window and the working allocation control. Capture TCP listener overflow,
syncookie or connection-reset counters when failures are at the frontend.
