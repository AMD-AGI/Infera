# Inference optimization workflows

| Workflow | Scope |
| --- | --- |
| [Serving optimization](serving-optimization/README.md) | Intake, baseline, repeatable diagnosis and optimization, and final qualification. |
| [DeepSeek-V4.1 C320 decode kernel optimization](dsv41-c320-decode-kernels/README.md) | SGLang 2P1D, medium-concurrency decode TPOT, from serving evidence to validated kernel integration. |

Each workflow template defines an Agent System task with leaves and typed
handoffs. [Export it to your workspace](../README.md#export-and-inspect-native-packages)
to inspect and run the native package. The [knowledge graph](../README.md#find-candidate-solutions)
is the evidence lookup used by the serving decision loop.
