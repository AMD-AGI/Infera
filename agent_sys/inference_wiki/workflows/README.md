# Inference optimization workflows

| Workflow | Scope |
| --- | --- |
| [Serving optimization](serving-optimization/README.md) | Intake, baseline, repeatable diagnosis and optimization, and final qualification. |
| [End-to-end decode kernel optimization](decode-kernel-optimization/README.md) | Reduce decode TPOT through served profiling, workset validation, Forge, reintegration and AKLR qualification. Native reference: DeepSeek-V4.1-Flash C320. |

Each workflow template defines an Agent System task with leaves and typed
handoffs. [Export it to your workspace](../README.md#export-and-inspect-native-packages)
to inspect and run the native package. The [knowledge graph](../README.md#find-candidate-solutions)
is the evidence lookup used by the serving decision loop.
