# Qwen3.8-Flash-Next SGLang serving binding stage per client-concurrency regime on MI455X

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:all` `bottleneck:capacity` `bottleneck:scheduling` `method:concurrency-sweep` `method:bottleneck-localization` `method:queue-analysis`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/trace-analysis/README.md).

## Purpose

Record how the stage that limited one aggregated SGLang TP1 server for Qwen3.8-Flash-Next on one MI455X GPU was located as the AgentX client lanes grew. Three regimes were read from server-side signals: device KV collapse when admission rose with the lanes, KV-cut and cap-stopped prefill passes under a fixed admission cap, and admission paced by the prefill-decode interval at c352. This is a diagnostic procedure; no concurrency comparison is published as a result.

## Run and environment

InferenceX AgentX FAST replay of `semianalysisai/cc-traces-weka-062126-256k@8fecd2fc` (InferenceX 125c038b, agentx-harness 1.0.14): 1,200 s scored window, one warmup request per lane, a fresh server per point and simulated MTP acceptance 2.32 for timing. Model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8` at bd6e49d9 on image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220`. Each point used one MI455X (gfx1250) GPU of a shared four-GPU node (node-a, node-b or node-c).

Stacks of the team fork `xiaobochen-amd/sglang`, branch `mi455_qwen38`:

- fix1: 5dbbffb024 plus the QSA cut-alignment fix, default scheduling, HiCache 298 GB, with the admission cap raised with the lanes.
- S2 and S3: fix1 plus the HC mix row threshold, shortest-prefill-first with prefill-decode interval 6, admission 192 and HiCache 450 GB. S2 used a Mamba cache of 960 and S3 one of 768.
- s7mgx4b: fork head 7a7f5ca1cd with tuned GEMM rows and local kernel switches, interval 10, admission 192, HiCache 450 GB with host-only Mamba checkpoints and a debug admission-stop log.

Details are in the [recorded environment](content/items/env/environment.md).

## Results

Regime 1 (fix1; minutes 6-19 of the scored window). Three c192 / admission-192 runs had device-hit input of 230.7-281.0k tok/s, host load-back of 1.697-2.102 GB/s, 178.7-184.8 running requests, a queue of 3.444-6.237 and 9.912-10.80 decode passes per second. The c224 / admission-224 run, whose command differs only in the two admission values and the port, had device-hit input of 36.52k tok/s and host-hit input of 271.7k tok/s against 109.1-135.2k. Its host load-back was 4.254 GB/s and its evictions 303.2k tok/s against 139.4-163.6k. It ran 205.1 requests with a queue of 61.29, made 7.539 decode passes per second and had a TTFT p50 of 14.46 s. Computed prefill input stayed at 30.68-32.68k tok/s. Binding stage: device KV capacity.

Regime 2 (S2 and S3, admission 192; client minutes 6-19). Prefill stayed at 1.993-2.056 passes/s and 25,911-27,439 computed tok/s while the queue mean at prefill lines grew from 68-69 to 157. Device KV cut 23.7-30.0 % of the prefill passes from c256 to c288, with a median of 0.19-0.20M tokens of headroom left. At S3 c320, KV cuts fell to 19.0 % while cap stops rose to 15.7 %. Binding stage: device KV, joined by the admission cap at c320.

Regime 3 (s7mgx4b, c352, 1,203 s admission log). 86.2 % of 41,647 scheduler steps deferred prefill because of the interval. 5,764 tried passes built 3,746 batches that admitted 15,441 requests (4.12 per batch). 61.2 % of the stops were the chunk budget; batch-full, no-allocatable and no-token stops never fired, and the full device KV pool was served by eviction (9.4M tokens evictable). With identical server commands, the running mean went from 114.07 (c352) and 114.05 (c368) to 116.81 (c384), while the waiting queue grew from 103.2 to 115.0 and 128.0, with at most 189 running against the cap of 192. Binding stage: the prefill cadence and the chunk budget.

Protocol boundary: FAST timing runs with simulated acceptance 2.32, not comparable with official 3,600 s results. Real-acceptance gates (InferenceX lm-eval GSM8K chat 5-shot at client concurrency 192): fix1 0.9788 on the byte-identical c192 / admission-192 command (the admission-224 point was not gated); no gate on the exact S2 or S3 commands; s7mgx4b 0.9803 strict / 0.9795 flexible with needles 50/50, run with the debug admission log as in the throughput runs plus a stream log and an extra load-back check mode (both off in the throughput runs).

## Reproduction

Fix the server command, including the admission cap and the scheduler flags, and change only the client lane count, with a fresh server per point on one GPU and one node. Read the score with qps and mean completed input length; input tokens were about 99 % of the scored tokens here. Per point, record device-hit and host-hit input, load-back and eviction rates, running and queue means, decode passes per second and TTFT. Classify the steady-window prefill passes as full, KV-cut or cap-stopped. When the running count stays below the cap with a queue, log the admission stop reason of every tried pass. Re-sweep after every capacity, kernel or host-pool change. The [primary evidence](content/README.md) gives the steps and the reading rules.

## Limitations

Score, qps and completed-input deltas between concurrency points are withheld. The S2 and S3 commands were never gated, and the later brackets rest on single runs within the FAST noise band of about 1-2 % or on anchors confounded by KFD queue evictions of the scheduler process (cause not established). Raising admission with the lanes appears only as the regime 1 diagnosis; its adverse throughput effect is withheld. The operating-point choice (c384 at admission 192) and the c416 point are withheld because the bracket top was flat within noise and c416 was confounded by KFD queue evictions of the scheduler process (cause not established). Every point is a single run except the fix1 c192 / admission-192 point (three runs); the regimes come from different stacks, nodes and windows, and the admission log and the S3 run directories were not archived.

## Evidence

- [Source provenance and digests](SOURCE.json)
- [Observations](content/items/result/observations.json)
- [Source artifact 1](content/items/artifacts/001-prefill-pass-classes-s2-s3.txt)
- [Source artifact 2](content/items/artifacts/002-steady-summary-s2-s3.txt)
- [Source artifact 3](content/items/artifacts/003-admission-log-reading-c352.txt)
- [Source artifact 4](content/items/artifacts/004-admission-log-finding-c352.txt)
