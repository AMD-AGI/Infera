# Qwen3.8-Flash-Next SGLang admission-cap binding diagnosis at client concurrency 192 on MI455X (FAST, admission 128)

Recorded historical evidence; no additional experiments were run during publication.

## Result

Diagnostic observations only; no throughput claim. One aggregated SGLang TP1 instance on one MI455X GPU with config hc (admission, `--max-running-requests`, 128), client concurrency 192 unless stated, FAST AgentX window (1,200 s, one warmup per lane) with simulated acceptance 2.32, not comparable with official 3,600 s results. Steady values are minutes 6-19 of the scored window, because 35-48 % of the traces send their first scored request at +290-310 s ([window regimes](items/artifacts/001-window-regimes.txt)).

1. **The cap is at its limit.** In steady prefill log lines the running batch averaged 126.8 of 128 (p10 126), running plus new requests equalled 128 in 94.5 % of prefill batches, and the queue held 55 / 68 / 79 requests at p10 / p50 / p90. Over the whole window the queue was above 0 in 81 % of 1 s slices; at c128 the cap was reached in 5.5 % of slices.
2. **Little's law closes at the queue.** 50.26 queued requests / 4.284 completions per s = 11.73 s, against a server queue time of 11.55 s and a client mean TTFT of 11.93 s. Queue time is 96.6 % of the server's 11.96 s TTFT (prefill forward 0.21 s), and TTFT does not depend on uncached tokens (Spearman 0.05). At c128 the same check closes at 0.97 s against 0.96 s.
3. **The occupancy reproduces.** An unchanged replicate on another GPU, 2.3 h later, showed running 126.9, queue 67.75 and TTFT p50 15.17 s in the steady window, against 126.9, 67.7 and 15.25 s.
4. **Move test.** With admission 160 at the same concurrency on the same GPU and an otherwise identical server command, the steady queue fell from 67.7 to 34.75 and the steady TTFT p50 from 15.25 s to 7.5 s, while the running batch sat at the new cap (158.8). Decode output stayed flat (4,084 tok/s at admission 128, 4,108 at admission 160) and decode passes fell from 13.78 to 11.07 per s.
5. **Code read.** In the scheduler of fork `5dbbffb024` each pass admits min(cap - running batch, free request rows) requests, and zero admissions mark the batch full; the queue exists because the cap leaves no slot.
6. **Not measured: GPU busy time.** No device timer ran and amd-smi took only start and end snapshots; the scheduler was never idle in the steady state; `sglang:utilization` is max(running/cap, token_usage/0.9), an occupancy gauge rather than GPU time.

Campaign verdict: at c192 with admission 128 the binding stage is the admission cap, on two direct signals (cap at its limit, Little's law closing at the queue) plus the move test. The rival hypothesis, a saturated GPU timeline, is not excluded.

[Structured observations](items/result/observations.json)

## Environment

The [recorded environment](items/env/environment.md) lists the model, image, fork commit, harness, protocol, acceptance mode, config hc and the node alias. The server command of the c192 / admission 128 point is in the [config hc excerpt](items/artifacts/007-config-hc-server-command.txt).

## Reproduce

1. Start one fresh server per point and run the FAST AgentX client at the target concurrency.
2. From the server's per-second metrics and log, read minutes 6-19 of the scored window next to the score: running, queue, TTFT p50, decode output and decode passes per second.
3. Cap at its limit: count the steady prefill batches whose running plus new requests equal the cap, and the 1 s slices with a queue above 0.
4. Little's law: divide the time-weighted queue by the completion rate, compare it with the server queue time and the client mean TTFT, and check that TTFT does not track uncached tokens.
5. Move test: raise the cap at fixed concurrency on the same GPU with an otherwise identical command, and replicate the base point before judging any delta.
6. Measure GPU busy time, for example with a device timer, before excluding GPU saturation.

## Limitations

GPU saturation is not excluded: no device timer ran, and at admission 160 the decode output did not rise, which fits a timeline near saturation as well as KV-edge effects (inferred; not separated). The throughput side of this sweep is withheld, because no real-acceptance gate covers the stack and its concurrency comparisons are neutral, negative or confounded by different GPUs and overlapping windows. The admission-160 score and input-rate changes are withheld as single runs near the KV edge inside an unmeasured noise band. An admission-192 attempt faulted on the GPU and is invalid.

## Evidence

- [Window regimes](items/artifacts/001-window-regimes.txt)
- [Cap occupancy and Little's law](items/artifacts/002-cap-occupancy-littles-law.txt)
- [Wait at admission on two signals](items/artifacts/003-wait-at-admission-two-signals.txt)
- [GPU busy time not measured](items/artifacts/004-gpu-busy-not-measured.txt)
- [Hypothesis matrix](items/artifacts/005-hypothesis-matrix.txt)
- [Scheduler admission code read](items/artifacts/006-scheduler-admission-code-read.txt)
- [Config hc server command](items/artifacts/007-config-hc-server-command.txt)
- [Structured observations](items/result/observations.json)

[Source manifest](../SOURCE.json)
