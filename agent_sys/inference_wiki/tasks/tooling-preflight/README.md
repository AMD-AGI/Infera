# Check the Agent System launch environment

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:auxiliary` `stage:all` `method:preflight` `method:serena` `method:lsp` `method:observability` `role:diagnostic`

## Purpose

Check the local Agent System package, Docker, Claude plugins, o11y and Serena before spending time or GPU allocations on a deployment.

## Inputs and prerequisites

The Infera checkout, Python and Agent System dependencies are sufficient for the package check. Full preflight runs in the actual launch environment with access to the approved tools and credentials.

## Procedure

Run `python3 agent_sys/inference_wiki/utils/preflight.py --package-only` or run it with `--project "$PWD"` to check the launch environment. Open the linked troubleshooting table for a failed component.

## Outputs and validation

The CLI reports each check and exits nonzero when a requested prerequisite fails. It does not dispatch package leaves.
For Graph diagnosis, preserve the check output and environment identity,
coverage and failed or skipped prerequisites under the
[diagnostic observation contract](../diagnostic-observations.md).

## Examples and handoffs

- [Cluster allocation and preemption](../../handoffs/glm-5-2/cluster-preemption/README.md)
- [Image provenance: in-image commits, not tags](../../handoffs/glm-5-2/image-provenance/README.md)
- [Operations: bring-up, images, nodes, hygiene](../../handoffs/glm-5-2/ops/README.md)
- [Delivering engine patches: runtime mounts, overlays, kit hooks](../../handoffs/glm-5-2/runtime-patch-delivery/README.md)
- [Same-node P and D containers: PID, port and IPC collisions](../../handoffs/glm-5-2/same-node-colocation/README.md)
- [Verified independent process namespace for co-located workers](../../handoffs/glm-5-2/samenode-pid-collision/README.md)
- [Disks, quotas and login-host limits](../../handoffs/glm-5-2/storage-host-limits/README.md)
- [Muse TP4 scratch allocation runtime stability fix](../../handoffs/muse-spark-open/muse-tp4-scratch-crash/README.md)
- [DeepSeek-V4.1 SGLang scratch and host-memory eviction diagnosis](../../handoffs/deepseek-v4-1-flash/dsv41-sglang-scratch-and-host-eviction-diagnosis/README.md)
- [DeepSeek-V4.1 vLLM HIP VMM host memory functional regression](../../handoffs/deepseek-v4-1-flash/dsv41-vllm-host-vmm-functional-check/README.md)

## Similar tasks

[RDMA and GEM diagnosis](../rdma-mooncake/README.md) checks devices, provider ABI and transport after launch prerequisites are established.

## Related tasks

[Serving optimization](../../workflows/serving-optimization/README.md) uses the results during intake.

## References

[Preflight commands and recovery](../../utils/preflight.md) · [Implementation](../../utils/preflight.py).
