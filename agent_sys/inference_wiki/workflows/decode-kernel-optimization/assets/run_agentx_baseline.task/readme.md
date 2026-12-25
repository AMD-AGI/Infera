# Measure the AgentX C320 baseline

Use the canonical Wiki Task `serving-experiment` for the requested pinned deployment, measurement and evidence contract. Adapt the result to this phase handoff.

Start an authorized 8-GPU MI355X placement with two P workers, one D worker and a router. In the archived layout each P worker was TP2 with attention DP2 and EP2, and D was TP4 with attention DP4 and EP4. Use the resolved SGLang commands, build, model, transport and image digest. Use `curl` and a known-answer needle during bring-up with native acceptance. Label any deliberate simulated-acceptance run as timing. Measure profiler-off AgentX at C320. Preserve the client summary, request timeline, rank-local D `Decode batch` records, resolved flags, intervals and repeat evidence.

Determine whether the operating point qualifies. Require profiling-phase D running p90 < 40 and at least 500 observed log lines in each of 1–20 and 21–40 before adopting historical per-bin assumptions. Keep ramp and drain separate from steady load. Compare profiler-off repeats under the same workload and state where the repeat ran. Only an on-node, back-to-back repeat estimates the local noise band. Use the actually configured latency and goodput checks, including request errors and timeouts.

Publish `AGENT_SYS_OUTPUT_AGENTX_E2E_BASELINE` with `items/text.json` fields `image_digest`, `engine_revision`, `layout`, `workload` (with `concurrency`), `runs`, `headline`, `decode_step_ms`, `isl_osl`, `running_per_rank`, `acceptance` and `replicate_delta_pct`, plus the optional `replicate_scope`. Attach the time-bounded, access-appropriate extracts for the next task. Distinguish client TPOT from the D log's estimate of per-iteration step.

Attach the source-format `items/result/summary.json` and each identified run’s `inferencex_result.json`, headline D Decode-batch gzip and timeline or client phase-start log. The validator recomputes the InferenceX metrics, D p90, bin counts and step medians, and repeat deltas. Keep run IDs, layout, image, headline and concurrency equal to the verified source summary.

Record the decoder attention-DP population in the layout (structured `decode.attention_dp_ranks`, or the historical descriptive `D TP4 attn-DP4` format), and retain Decode-batch lines with actual rank identities from all D workers. The topology check requires the measured population to agree.

Use `headline_run` to identify the baseline, and `runs[].dir` for each
run directory relative to the Handoff. Include distinct run IDs and the
per-run image, `tok_s_gpu` and `tpot_ms_p50`. Preserve all overlapping
run fields exactly. Copy `headline`, `decode_step_ms` and `isl_osl` unchanged.
Project `d_running_per_rank` to `running_per_rank` (at least p50 and p90)
and `accept_len` to `acceptance` (at least `simulated` and `value`).
In `noise` include the repeat count `replicates` and ordered `runs` starting
with the headline. Use two or more distinct same-image runs. Copy all
`noise.*_delta_pct` values to `replicate_delta_pct`. Include `replicate_scope`
only when each repeat has a recorded `node` identifier. Set it to `same-node`
if all match and `cross-node` otherwise.
