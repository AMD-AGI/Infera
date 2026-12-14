# Operations pitfalls

| Signal | First check | Next decision |
|---|---|---|
| Throughput shifts after an image or node change | Digest, effective runtime/env, GPU health/placement, client or JIT state | Repeat the previous control before interpreting candidate deltas |
| Knob appears neutral | Live config and engagement plus fallback logs | Classify an inert knob separately from a measured neutral lever |
| Runtime resource abort | Per-rank scratch, VRAM, graph reserve, other processes and lease logs | Repeat control on the same GPUs; check whether the failure follows the setting |
| A/B changes when workers overlap | JIT cache path, GPU half, pinned RAM, host shared memory, first-touch/weight locality | Rerun in isolation or swap arms by assignment |
| Gaps only in benchmark tails | Worker lifetime, lease deadline and scored-window completion | Preserve partial artifacts and give a separate verdict |
| Trace files missing after a node exit | Node-local log transfer and artifact validation | Save raw hashes and reduced summaries before allowing lease release |
| Hang or abrupt phase loss | Gap timestamp, rank-aware state, known controller vs GPU resource failure | Keep control and recovery log, and protect foreign jobs |

Check enough capacity for both variants and for the data written by the collector. Pin immutable launch scripts for in-flight runs. Keep one isolated temporary tree, avoid sharing writable caches with other jobs, and stop only owned processes. If experiment pauses wait on approval or node grants, periodically verify the process and actual lease state.

For Git and image migration, compare source, mounted overrides and entrypoint defaults on each engine. A tag, artifact label or launch flag is weaker evidence than a digest and observed runtime behavior.

Detailed GLM-5.2 version with commands, values and incidents: [pitfalls-ops.md](../handoffs/glm52-case-study/items/references/pitfalls-ops.md).
