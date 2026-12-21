# DeepSeek-V4.1 prefill affinity with conversation-local routing

## Purpose

Preserve per-conversation affinity on the prefill side to keep prefix reuse. The source compared the existing cache-aware router with consistent hashing and a larger cache-aware metadata tree.

## Result

The measured default cache-aware metadata tree held 2^26 characters (~17.7M tokens) per rank, independently of the device and host KV storage (~36M / ~55M tokens/rank). In the source reference, host backups were 190–196M tokens per prefill engine and there were only 71–74 load-backs; host hit share 1.0%. Affinity cases measured 8.3–8.6% host share; P queue/rank and D transfer occupancy changed as recorded in the diagnostic table. The source does not establish independently qualified throughput for those comparisons.

[Selected measured result](items/result/summary.json).

## Reproduction

Use the [recorded procedure](items/command) with the supplied kit.

[Measured independent router/engine metadata observations](items/result/router-affinity-diagnostic-source.md).

## Boundary

Long multi-turn workload, C768, 1,200-second source measurement. Single runs on different clusters and no separately established native output gate for the scored comparisons. Treat the observed queue and cache states as diagnostic evidence.
