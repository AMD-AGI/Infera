# Measure the AgentX C320 baseline

Use the canonical Wiki Task `serving-experiment` for the requested pinned deployment, measurement and evidence contract. Adapt the result to this phase handoff.

Start an authorized 8-GPU MI355X placement with two P workers, one D worker and a router. In the archived layout each P worker was TP2 with attention DP2 and EP2, and D was TP4 with attention DP4 and EP4. Use the resolved SGLang commands, build, model, transport and image digest. Use `curl` and a known-answer needle during bring-up with native acceptance. Label any deliberate simulated-acceptance run as timing. Measure profiler-off AgentX at C320. Preserve the client summary, request timeline, rank-local D `Decode batch` records, resolved flags, intervals and repeat evidence.

Determine whether the operating point qualifies. Require profiling-phase D running p90 < 40 and at least 500 observed log lines in each of 1–20 and 21–40 before adopting historical per-bin assumptions. Keep ramp and drain separate from steady load. Compare profiler-off repeats under the same workload and state where the repeat ran. Only an on-node, back-to-back repeat estimates the local noise band. Use the actually configured latency and goodput checks, including request errors and timeouts.

Publish `AGENT_SYS_OUTPUT_AGENTX_E2E_BASELINE` with `items/text.json` fields `image_digest`, `engine_revision`, `layout`, `workload`, `runs` and `headline`. Attach the time-bounded, access-appropriate extracts for the next task. Distinguish client TPOT from the D log's estimate of per-iteration step.
