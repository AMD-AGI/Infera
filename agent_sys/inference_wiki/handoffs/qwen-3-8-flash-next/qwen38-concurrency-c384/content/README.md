# Qwen3.8-Flash-Next SGLang serving binding stage per client-concurrency regime on MI455X

Recorded historical evidence; no additional experiments were run during publication.

## Result

One aggregated SGLang TP1 server for Qwen3.8-Flash-Next on one MI455X GPU was driven by an AgentX closed-loop replay at rising client concurrency. In three regimes, the binding stage was located from server-side signals rather than from the score. Every value is transcribed from the archived originals in [observations.json](items/result/observations.json).

### Regime 1: admission raised with the lanes (fix1 stack)

The c192 and c224 server commands differ only in `--max-running-requests` and `--cuda-graph-max-bs-decode` (192 or 224) and the port. Means over minutes 6-19 of the scored window (server metrics in 1 s slices); three c192 runs against one c224 run, all on node-a:

| Signal | c192, admission 192 (3 runs) | c224, admission 224 |
|---|---:|---:|
| Device-hit input, k tok/s | 230.7-281.0 | 36.52 |
| Host-hit input, k tok/s | 109.1-135.2 | 271.7 |
| Computed prefill input, k tok/s | 30.68-32.68 | 32.52 |
| Host load-back, GB/s | 1.697-2.102 | 4.254 |
| Device KV evictions, k tok/s | 139.4-163.6 | 303.2 |
| Running requests | 178.7-184.8 | 205.1 |
| Waiting queue | 3.444-6.237 | 61.29 |
| Decode passes per second | 9.912-10.80 | 7.539 |
| TTFT p50, s | 0.9435-1.65 | 14.46 |

Prefix hits moved from device memory to host load-backs while computed prefill stayed level, and decode passes slowed. The campaign read this as device KV no longer holding about 205 running contexts plus their cached prefixes: device KV capacity bound.

### Regime 2: fixed admission 192, lanes above it (S2 and S3 stacks)

Prefill passes in the steady window (client minutes 6-19, 840 s) were classified as full (used the 16,384-token chunk budget), KV-cut (ended with budget left, below the admission cap, with a non-empty queue) or cap-stopped (ended at the admission cap of 192):

| Point | Prefill passes/s | Computed prefill tok/s | KV-cut share | Cap-stopped share | KV headroom p50 of cut passes | Queue mean at prefill lines |
|---|---:|---:|---:|---:|---:|---:|
| S2 c256, node-c | 1.993 | 25,911 | 28.6 % | 5.7 % | 0.19M | 69 |
| S2 c256, node-b | 2.023 | 27,439 | 23.7 % | 4.6 % | 0.19M | 68 |
| S2 c288, node-b | 2.049 | 26,753 | 30.0 % | 2.3 % | 0.19M | 115 |
| S3 c288, node-c | 2.019 | 26,134 | 27.9 % | 6.4 % | 0.20M | 116 |
| S3 c320, node-c | 2.056 | 26,732 | 19.0 % | 15.7 % | 0.30M | 157 |

Prefill work stayed level while the queue grew with the lanes. Up to c288 device KV cut 23.7-30.0 % of the passes, with a median of 0.19-0.20M tokens of headroom left. At S3 c320, KV cuts fell to 19.0 % while cap stops rose to 15.7 %: device KV and the admission cap both bound.

### Regime 3: admission paced by the prefill-decode interval (s7mgx4b stack, c352)

A debug admission-stop log covered the 1,203 s scored window of the c352 run:

- 86.2 % of 41,647 scheduler steps deferred prefill because of the prefill-decode interval of 10;
- 5,764 tried prefill passes built 3,746 prefill batches that admitted 15,441 requests (4.12 per batch);
- stop reasons: chunk budget exhausted 61.2 %, empty queue 35.0 % (ramp and idle), pass budget 2.6 %, queue scanned 1.2 %; batch full, no allocatable slot and no token never fired;
- in steady state 126-148 requests waited and 105-160 ran, and every tried pass ended on the chunk budget after 4-5 admissions; device KV had 11.9k free tokens and 9.4M evictable tokens, so the full pool was served by eviction.

With byte-identical server commands and environments on node-b/gpu3, raising the client lanes changed the running mean only from 114.07 (c352) and 114.05 (c368) to 116.81 (c384), while the waiting-queue mean grew from 103.2 to 115.0 and 128.0; the running maximum stayed at 185-189, below the cap of 192. The prefill cadence and the chunk budget paced admission; the admission cap and device KV did not.

### Protocol and correctness boundary

All observations come from InferenceX AgentX FAST timing runs: 1,200 s scored window, one warmup request per lane, a fresh server per point and simulated MTP acceptance 2.32. They are not comparable with official 3,600 s results. Real-acceptance gates (InferenceX lm-eval GSM8K chat 5-shot at client concurrency 192):

- fix1: 0.9788 strict and flexible on the byte-identical c192 / admission-192 server command (without the simulated-acceptance variables); the admission-224 point was not gated.
- S2 and S3: no gate ran on the exact server commands.
- s7mgx4b: 0.9803 strict and 0.9795 flexible with a multi-needle test 50/50; the gate ran with the debug admission log on, as in the throughput runs, and with a stream log and an extra load-back check mode on (both off in the throughput runs). Its raw gate files were not archived; the result is the recorded run conclusion.

## Environment

[Recorded environment](items/env/environment.md): model, image, workload, protocol, node aliases and the code and flags of the fix1, S2, S3 and s7mgx4b stacks.

## Reproduce

1. Fix the server command, including the admission cap (`--max-running-requests`, decode graphs to the same size) and the scheduler flags. Change only the client lane count, with a fresh server per point, on one GPU and on one node within a bracket.
2. Read the score next to its parts. In this workload the score is about qps × mean completed input length: input tokens made up 99.02-99.07 % of the scored tokens in five archived client summaries, and qps × mean input length matched the input throughput within 0.4 % (derived). Record qps and completed input length with every point, because the completed request mix can differ between lane counts.
3. From the server metrics in a steady window, record device-hit and host-hit input, computed prefill input, host load-back and eviction rates, running and queue means, decode passes per second and TTFT.
4. Classify every prefill pass in the steady window as full, KV-cut or cap-stopped from the scheduler's prefill log lines: new tokens of the pass, KV headroom after it, running count against the cap and whether the queue was empty.
5. When the running count stays below the cap with a standing queue, log the admission stop reason of every tried pass and the number of scheduler steps that deferred prefill.
6. Read the binding stage. A collapse of device-hit input with a surge of host load-backs means device KV binds. A high KV-cut share means device KV limits admission. A rising cap-stopped share means the admission cap binds. When deferred steps dominate and passes end on the chunk budget without cap or KV stops, the prefill cadence binds.
7. Re-sweep after every capacity, kernel or host-pool change.

The timeline tool and the pass classifier were campaign instrumentation; their archived outputs are transcribed in the observations or excerpted under `items/artifacts/`. The admission-stop log was a local debug log of the measured tree, and only the campaign's readout of it is archived. None of these tools is published.

## Limitations

- Score, qps and completed-input deltas between the concurrency points are withheld. The S2 and S3 commands were never gated. The later brackets rest on single runs within the FAST noise band of about 1-2 %, and some anchors were confounded by KFD queue evictions of the scheduler process (cause not established).
- Raising admission together with concurrency is published only as the regime 1 diagnosis; its throughput effect is withheld as an adverse change, and the c224 / admission-224 point was not gated.
- The choice of an operating point (c384 with admission 192) and the c416 point on a later stack are withheld: the top of the bracket was flat within noise, and c416 was confounded by KFD queue evictions of the scheduler process (cause not established).
- Each point is a single run, except the fix1 c192 / admission-192 point (three runs). The regimes were observed on different stacks and nodes, and the windows differ: server minutes 6-19 (regime 1), client minutes 6-19 (regime 2), the 1,203 s scored window (admission log) and the whole server run (regime 3 running and queue means).
- The S3 run directories were not archived; their steady-window outputs were. The admission-stop log itself was not archived; its counts come from the campaign's recorded readout of it.

## Evidence

- [Observations with units, scope and source digests](items/result/observations.json)
- [Recorded environment](items/env/environment.md)
- [001-prefill-pass-classes-s2-s3.txt](items/artifacts/001-prefill-pass-classes-s2-s3.txt)
- [002-steady-summary-s2-s3.txt](items/artifacts/002-steady-summary-s2-s3.txt)
- [003-admission-log-reading-c352.txt](items/artifacts/003-admission-log-reading-c352.txt)
- [004-admission-log-finding-c352.txt](items/artifacts/004-admission-log-finding-c352.txt)

[Source manifest](../SOURCE.json)
