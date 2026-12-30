# Qwen3.8-Flash-Next SGLang admission-cap binding diagnosis at client concurrency 192 on MI455X (FAST, admission 128)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:all` `bottleneck:scheduling` `method:bottleneck-localization` `method:littles-law` `method:measure-queue-wait` `method:queue-analysis`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable Tasks: [trace analysis](../../../tasks/trace-analysis/README.md) and [queue residence](../../../tasks/queue-residence/README.md).

## Purpose

Localize the binding stage of a FAST AgentX operating point before changing anything. At client concurrency 192 with admission (`--max-running-requests`) 128, two direct signals and a move test placed the wait at the admission cap. The record keeps the diagnostic procedure and its observations, not throughput scores.

## Run and environment

2026-12-21 on node-a, a shared four-GPU host: one aggregated SGLang TP1 instance per AMD Instinct MI455X GPU (gfx1250), SGLang fork `5dbbffb024` (fork PR #61) on image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220`, config hc (admission 128, HiCache 298 GB, NEXTN 3 steps), InferenceX AgentX FAST (1,200 s window, one warmup per lane) with MTP timed at simulated acceptance 2.32 and a fresh server per point. Steady readouts use minutes 6-19 of the scored window. Details are in the [recorded environment](content/items/env/environment.md).

## Results

Observations only; no throughput claim. FAST protocol (1,200 s window, one warmup per lane) with simulated acceptance 2.32, not comparable with official 3,600 s results; no real-acceptance gate covers this stack, and the diagnosis makes no output-quality claim.

- Cap at its limit (c192, admission 128): running plus new requests equalled the cap in 94.5 % of steady prefill batches (running mean 126.8 of 128; queue p10 / p50 / p90 55 / 68 / 79). The queue was above 0 in 81 % of 1 s slices, while at c128 the cap was reached in 5.5 % of slices.
- Little's law closes at the queue: 50.26 queued requests / 4.284 completions per s = 11.73 s, against a server queue time of 11.55 s and a client mean TTFT of 11.93 s. Queue time is 96.6 % of the server TTFT, and TTFT does not depend on uncached tokens (Spearman 0.05).
- An unchanged replicate on another GPU reproduced the steady occupancy: running 126.9, queue 67.75 and TTFT p50 15.17 s, against 126.9, 67.7 and 15.25 s.
- Move test, admission 160 on the same GPU: the steady queue fell from 67.7 to 34.75 and the steady TTFT p50 from 15.25 s to 7.5 s, with the running batch at the new cap (158.8). Decode output stayed flat (4,084 tok/s at admission 128, 4,108 at admission 160) and decode passes fell from 13.78 to 11.07 per s.
- Not measured: GPU busy time. No device timer ran, the scheduler was never idle in the steady state, and `sglang:utilization` is an occupancy gauge.

## Reproduction

Start a fresh server per point and read minutes 6-19 next to the score. Check cap occupancy and Little's law before moving the cap; then move the cap at fixed concurrency on the same GPU with an otherwise identical command, and replicate the base point before judging a delta. Measure GPU busy time before excluding GPU saturation. The steps and the config hc command are in the [primary evidence](content/README.md).

## Limitations

GPU saturation is not excluded, because no device timer ran and the decode output did not rise at admission 160. All throughput comparisons of the sweep are withheld, because no real-acceptance gate covers the stack and the comparisons are neutral, negative or confounded by different GPUs and overlapping windows. The admission-160 score change is withheld as a single run near the KV edge inside an unmeasured noise band, and an admission-192 attempt is excluded because it faulted on the GPU.

## Evidence

- [Historical evidence projection](content/README.md)
- [Structured observations](content/items/result/observations.json)
- [Recorded environment](content/items/env/environment.md)
- [Source manifest](SOURCE.json)
