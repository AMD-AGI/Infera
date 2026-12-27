# main — decode-kernel-optimization

Reduce decode TPOT on the medium-concurrency DeepSeek-V4.1-Flash SGLang PD deployment.

This task runs nothing itself; its work is its subgraph.

| task | agent | inputs | outputs | goal |
|---|---|---|---|---|
| `prepare_inproc_tools` | ai | — | inproc_tool_kit | Prepare Tool 2 and Tool 3 for the resolved SGLang decode image. |
| `run_agentx_baseline` | ai | — | agentx_e2e_baseline | Measure the profiler-off C320 baseline, load and repeat evidence. |
| `derive_decode_load_shapes` | ai | agentx_e2e_baseline | decode_load_shapes | Derive rank-local bins, graph rows and workload length caps. |
| `profile_served_decode` | ai | agentx_e2e_baseline, decode_load_shapes | served_profile_summary | Capture calibrated served phases and the top operator families by bin. |
| `build_operator_workset` | ai | inproc_tool_kit, decode_load_shapes, served_profile_summary | operator_workset_summary | Extract Tool 2 and Tool 3 comparisons and candidate operator worksets. |
| `gate_workset_parity` | program | decode_load_shapes, served_profile_summary, operator_workset_summary | workset_parity | Gate each candidate graph bucket against paired live and in-process records. |
| `forge_decode_kernels` | ai | operator_workset_summary, workset_parity | kernel_campaign_summary | Optimize and remeasure eligible decode operators on sealed worksets. |
| `reintegrate_decode_kernels` | ai | inproc_tool_kit, agentx_e2e_baseline, workset_parity, kernel_campaign_summary | kernel_reintegration_result | Evaluate active D-only kernels with in-process and same-node serving A/B. |
| `qualify_aklr_contribution` | ai | kernel_campaign_summary, kernel_reintegration_result | aklr_pr_record | Record native AKLR workloads, route eligibility and contribution evidence. |
