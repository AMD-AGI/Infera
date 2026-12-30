# Qwen3.8-Flash-Next SGLang prefill-decode interval 8 against 6 under shortest-prefill-first on MI455X

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:p` `stage:d` `bottleneck:scheduling` `method:scheduling` `method:spf`

**Primary evidence** [Native evidence record](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

One aggregated SGLang instance runs prefill and decode on the same GPU. `--prefill-decode-interval N` makes the scheduler run N decode rounds after each prefill batch before the next prefill, once at least `--prefill-decode-interval-min-bs` requests are running. This record shows that, under shortest-prefill-first scheduling on the Qwen3.8-Flash-Next stack with the newer decode kernels, an interval of 8 beats the earlier value of 6 in a matched, gated comparison.

## Run and environment

One MI455X GPU (TP1) of a shared node, the same GPU for all runs. Image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220` (pinned by digest), xiaobochen-amd/sglang `mi455_qwen38` at 8fcc2229a5 with the PR heads #77 and #78 merged, aiter fork `mi455_qwen38` at f0324c5c. Model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8`, MTP 3/1/4, admission 192, chunked prefill 16,384, HiCache 450 GB. Scheduler bundle `--schedule-policy shortest-prefill-first --prefill-decode-interval-min-bs 44 --scheduler-recv-interval 1`; the arms differ only in `--prefill-decode-interval` (6 or 8). InferenceX AgentX FAST (1,200 s window, one warmup per lane) at client concurrency 288 with simulated MTP acceptance 2.32 for timing. Details: [recorded environment](content/items/env/environment.md).

## Results

Interval 8 scored 757,332 and 756,805 AgentX total tok/s/GPU against 731,018 at interval 6: +3.56 % on the pair mean (matched: same GPU, protocol and command except the interval; the interval-6 run ran between the reference and its replicate, which differ by 0.07 %). Second signals: qps 8.627 / 8.592 against 8.345, ITL p50 17.63 / 17.68 against 22.11 ms, P90 interactivity 52.5 / 51.8 against 41.6 tok/s/user; mean running requests 117.2 / 115.7 against 132.8 and waiting requests 51.0 / 49.3 against 33.3.

Protocol boundary: InferenceX AgentX FAST (1,200 s, one warmup per lane), simulated acceptance 2.32 for timing; not comparable with official 3,600 s results. Correctness: the exact interval-8 server command passed a real-acceptance gate (InferenceX lm-eval GSM8K chat 5-shot at concurrency 192: 0.9750 strict, 0.9742 flexible; multi-needle 40/40 at 16k-160k tokens; chat check correct).

## Reproduction

`sh content/items/command` replays the saved evidence on CPU: it validates `content/items/result/summary.json` and recomputes the comparison. For a live reproduction, use the sanitized command and environment in `content/items/result/raw/server-1.txt` on one GPU, run the interval-8 reference, the interval-6 arm and a replicate with a fresh server each, confirm `scheduler_recv_interval=1` in `server_args`, and gate the chosen command with real acceptance. Steps: [native evidence record](content/README.md).

## Limitations

Only intervals 6 and 8 are ranked; runs at 10 (on this and other stacks) and at 15 (on a later stack) are not admitted (8 against 10 stayed inside the FAST noise), so the record does not establish 8 as the best value. The gain of the shortest-prefill-first bundle over first-come-first-served scheduling is withheld: its stack was never gated with the bundle and most of its FAST-window gain came from one burst minute. There is one control run, the gate covers the exact interval-8 command at concurrency 192 rather than the c288 load, and the longer interval raised mean TTFT (3.66 and 4.01 s against 3.30 s). KFD queue-eviction shares were not recorded for the control and the reference interval-8 run; the second signals (qps, ITL and running batch) are the guard against an eviction artifact.

## Evidence

- [Native evidence record](content/README.md)
- [Result summary](content/items/result/summary.json)
- Sanitized run summaries: [r32n, interval 6](content/items/result/raw/run-1.json), [r28n, interval 8](content/items/result/raw/run-2.json), [r33n, interval 8 replicate](content/items/result/raw/run-3.json)
- [Sanitized server command and environment](content/items/result/raw/server-1.txt)
- [Original source and publication inventory](SOURCE.json)
