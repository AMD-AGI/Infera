# Check the Agent System launch environment

**Tags** `scope:di` `goal:max-tput` `kind:tool` `agent_sys_type:task` `main_propose:auxiliary` `stage:all` `method:preflight` `method:serena` `method:lsp` `method:observability`

## Purpose

Check the local Agent System package, Docker, Claude plugins, o11y and Serena before spending time or GPU allocations on a deployment.

## Inputs and prerequisites

The Infera checkout, Python and Agent System dependencies are sufficient for the package check. Full preflight runs in the actual launch environment with access to the approved tools and credentials.

## Procedure

Run `python3 agent_sys/inference_wiki/utils/preflight.py --package-only` or run it with `--project "$PWD"` to check the launch environment. Open the linked troubleshooting table for a failed component.

## Outputs and validation

The CLI reports each check and exits nonzero when a requested prerequisite fails. It does not dispatch package leaves.

## Examples and handoffs

**Simple tool**. Its result belongs to the local launch environment and is not a transferable historical handoff. The underlying package smoke uses the runnable [Agent System hello world](../../../examples/01_hello_world/README.md).

## Similar tasks

[RDMA and GEM diagnosis](../rdma-mooncake/README.md) checks devices, provider ABI and transport after launch prerequisites are established.

## Related tasks

[Serving optimization](../../workflows/serving-optimization/README.md) uses the results during intake.

## References

[Preflight commands and recovery](../../utils/preflight.md) · [Implementation](../../utils/preflight.py).
