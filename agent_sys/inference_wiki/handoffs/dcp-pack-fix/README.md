# DCP pack fix: cached device metadata + priority stream (+23.8 %)

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/README.md)

## Purpose

Takeaway for a new model: if PD transfer latency is high while the NIC is idle, time each sub-step of the sender (queue, pack, RDMA call, sync) before you touch the network. Keep transfer-side kernels off the compute default stream and avoid per-call pageable H2D metadata. Removing a stream wait is a correctness decision, so prove the data is ready on every send path. The upstreamed revision (sglang PR

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/README.md)
