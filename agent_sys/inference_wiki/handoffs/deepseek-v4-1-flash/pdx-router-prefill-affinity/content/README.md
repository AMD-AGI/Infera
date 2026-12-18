# DeepSeek-V4.1 prefill affinity with conversation-local routing

## Purpose

Preserve per-conversation affinity on the prefill side to keep prefix reuse. The source compared the existing cache-aware router with consistent hashing and a larger cache-aware metadata tree.

## Result

Reference 202,045.1 tok/s/GPU; consistent hashing E1 329,793.7 (+63.2%); enlarged cache-aware tree E1b 339,481.3 (+68.0%). Selected source also retains TTFT, ITL, cache hit and host-tier usage at each arm.

[Selected measured result](items/result/summary.json).

## Reproduction

Use the [recorded procedure](items/command) with the supplied kit.

## Boundary

Long multi-turn workloads, c768, recorded engine and fast 1,200-second measurement. Compare workloads under the actual accepted correctness and latency contract.
