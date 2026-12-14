# Select a tool for the evidence gap

| Question | Start with |
|---|---|
| Did the run measure the intended work? | Effective config diff, run timestamps, exported result accounting and request joins |
| Which stage queues first? | Scheduler state histograms, per-rank queue series and a same-window timing breakdown |
| Are high cache gauges useful? | Per-request admission match, host/device residency, evictions and actual recompute |
| Where did time disappear? | Long-window TP0/rank gap scan, per-minute scores, host scheduler spans and GPU idle |
| Is a kernel candidate representative? | Live shape capture or calibrated profiler followed by mode/shape matched micros |
| What is safe to publish? | Evidence provenance, independent correctness gate and arithmetic validation |

The [bundled tools](../tools/README.md) contain log parsers, sample probes and supervised run wrappers. Check each parser's log format, rank selection, units and time window with a small sample before using its aggregate. Add a parser only when an existing one cannot express the evidence. Use engine-specific examples in the [knowledge map](knowledge-map.md).

For current kernel work use the [Forge route](../../forge-migration.md). Measure the end-to-end control separately from the profiler session.

Detailed GLM-5.2 version with commands, values and incidents: [tools.md](../handoffs/glm52-case-study/items/references/tools.md).
