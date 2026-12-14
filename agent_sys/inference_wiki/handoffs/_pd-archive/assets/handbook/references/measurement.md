# Measurement and attribution

## 1. Keep the score and work together

Over the scored population, serving throughput per GPU is the completed request rate times mean total tokens per request, divided by occupied GPUs, subject to the harness's exact accounting. Report input and output throughput separately when the trace is dominated by cached input. Report mean ISL, OSL, request counts and errors, TTFT and the requested interactivity metric. Use per-request response metrics and a consistent success definition.

Trace lane count differs from active concurrency because of recorded inter-turn waits and dependent work. Estimate in-flight requests from request rate and residence time on a steady window, then compare with scheduler counts. A rise in queueing or a shift toward short early turns can reduce credited tokens even when the total hit ratio rises.

## 2. Freeze the protocol

Pin client, seed, dataset/revision, score definition, warmups per lane or fixed window, score duration, concurrency, load contract and speculative acceptance. Archive effective flags and env values except secret material. Retain key run and node identities and fully account for failed or truncated windows. Startup warms compilation and caches differently. State whether the process and cache are fresh, explicitly reset or intentionally reused.

Keep short screens directional. Use interleaved A/B or AB/BA on the same node and GPU set for a decision near noise. Record which GPU half ran each arm. If different halves are necessary, swap assignments and isolate overlapping workloads.

## 3. Compare the right thing

| Claim | Use |
|---|---|
| Causal lever | One meaningful difference, same effective scope, engagement evidence and observed replicate spread |
| New operating point | Repeated points on each side of the knee, invariant stack where possible, request mix and latency |
| Baseline recovery | Fault signature and paired runtime controls; compare later improvements against the repaired baseline |
| Release or port | Separately reproduced fixed-bundle comparisons and explicit runtime/draft/correctness differences |
| Profiler or microbench | Window/shape and provenance, measured times and an end-to-end check when kept |

Compute `100 * (mean(candidate)/mean(control)-1)` over comparable arms. Keep historical baselines and publication references separate. Gains from different contracts, controls or layouts cannot be summed as a waterfall.

## 4. Check work accounting and outliers

Recompute cache and request counts over the actual scored window. Check if each counter is a delta, gauge, all-call statistic, admitted request count, or token count. Avoid combining nested time spans. Join by conversation and turn with a fixed population when comparing equivalent work. A failed matched run remains visible. Report the effect with and without a suspect sample only where the excluded result has an evidence-based invalidation or separately identified regime.

Detailed GLM-5.2 version with commands, values and incidents: [measurement.md](../handoffs/glm52-case-study/items/references/measurement.md).
