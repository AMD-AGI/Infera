# Reintegrate the candidate into the D engine

Follow `kf_kernel_optimization` for candidate engagement and qualification, and `serving-experiment` for the controlled serving arm.

Use the resolved baseline stack, Tool 3 kit, parity receipt and candidate source. Keep the overlay D-only and verify the final worker commands, image digest, immutable implementation, per-operator/per-rank dispatch hits and fallbacks. Above the verified graph buckets and request caps retain original dispatch. Delay live A/B if the sealed workset or Tool 3 screen failed its target and no explicit historical or current exception applies. While iterating use basic curl plus a known-answer needle.

For staged qualification verify operator correctness with production-sized pools, compare an in-process A/B first, and then perform a same-node, same-workload profiler-off native versus overlay A/B with a measured local repeat/noise band. Assess P, router and throughput as context. Match load, graph, scheduler and acceptance mode. Confirm active serving paths and MoE routing against the reference. Check the routing L1 SGLang contract on the exact claimed overlay, with 0.3 the DeepSeek screening limit. At phase and final gates require native acceptance and workload correctness. Keep simulated acceptance results explicitly timing-only and treat missing routing checks as open.

Publish `AGENT_SYS_OUTPUT_KERNEL_REINTEGRATION_RESULT` with `items/text.json` fields `status`, `candidate_scope`, `inproc_ab`, `serving_ab`, `engagement` and `correctness`. Lower TPOT alongside changed routing or invalid numerics is a rejected candidate.

Attach the source-format `items/result/summary.json` and `e2e_ab.csv`. Copy `candidate_scope`, `inproc_ab` and `status` unchanged. Preserve the actual source `e2e`, `engagement` and `accuracy_guard` as downstream serving_ab, engagement and correctness. The validator recomputes the matched serving/noise/acceptance and routing gates from the table and guard; open results preserve missing evidence honestly. Kept outputs include `accuracy_guard.independent_reference_passed: true`, `acceptance_mode: native` and an evidence reference for the exact serving build.

Include `e2e.base_tag` and `e2e.new_tag` in the summary. They select the
`run_tag` rows in `e2e_ab.csv`. Record `tpot_ms.base` and `tpot_ms.new` from
the table, plus `e2e.same_node` and, when kept, `e2e.noise_band_pct`.
Use CSV columns `run_tag,arm,node,image,kernel_set,accuracy,tpot_p50_ms,d_step_1_20_ms,d_step_21_40_ms,accept_mean`.
For a kept result, set `engagement.status` to `measured` with an `evidence`
reference to the per-operator, per-rank dispatch hits, and give the guard's
`run_tag` and `moe_routing_l1` on the exact candidate kernel set. Always include
`engagement` and `accuracy_guard` as objects in the source. For other
statuses an unmeasured field may use `{"status":"not_measured","reason":"..."}`
with the actual reason, or `{}`. Mirror it exactly in `items/text.json`.
