# Qwen3.8-Flash-Next SGLang shortest-prefill-first ranking with an in-place prompt match and ranking-match reuse on MI455X

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:p` `bottleneck:cpu` `bottleneck:scheduling` `method:scheduling` `method:spf` `method:profiling`

**Primary evidence** [Native evidence record](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

SGLang's shortest-prefill-first ranking matches every waiting request against the prefix tree on every prefill-scheduling pass, on the CPU between forward passes. With about 120 waiting requests of about 86k tokens, that work left the GPU idle. xiaobochen-amd/sglang#83 ranks a not-yet-decoded request on its prompt in place and, with `SGLANG_OPT_SPF_RANK_REUSE=1`, reuses a request's last ranking match. This record shows the matched end-to-end gain, a device-timer split that locates the saved time, and the real-acceptance gate.

## Run and environment

One MI455X GPU (TP1) of a shared node, the same GPU for every run. Image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220` (pinned by digest); control xiaobochen-amd/sglang `mi455_qwen38` at fd490bb5, candidate fd490bb5 plus the change of PR #83 (squashed head 52f29f3b) with the flag on; aiter fork `mi455_qwen38` at 7c7a32bb. Model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8`, MTP 3/1/4, admission 192, shortest-prefill-first with prefill-decode interval 10 and min-bs 44, HiCache 450 GB with a 110 GB host Mamba share. InferenceX AgentX FAST (1,200 s window, one warmup per lane) at client concurrency 384 with simulated MTP acceptance 2.32 for timing. Details: [recorded environment](content/items/env/environment.md).

## Results

With the change and the flag on, the candidate scored 928,738 and 941,460 AgentX total tok/s/GPU against 913,036 for the same tree without it: +2.42 % on the pair mean (matched: same GPU, protocol and server command; only the sglang tree and the flag differ). Decode token rate +1.70 % and +1.81 %, prefill-plus-decode cycle 281.12 -> 274.64 / 275.74 ms. Device-timer A/B on the same GPU: `get_next_batch_to_run` time with no forward in flight at one or both ends fell from 8.21 % to 4.26 % of wall time (difference -3.91 points, 95 % CI -5.67 to -2.14) and forward occupancy rose from 87.25 % to 89.83 % (+2.57 points, 95 % CI 1.11 to 4.03).

Protocol boundary: InferenceX AgentX FAST (1,200 s, one warmup per lane), simulated acceptance 2.32 for timing; not comparable with official 3,600 s results. Correctness: the candidate stack with the flag passed a real-acceptance gate (InferenceX lm-eval GSM8K chat 5-shot at concurrency 192: 0.9788 strict and flexible; needles 50/50 at 16k-200k tokens; chat check correct). CPU tests of the change pass with the flag off and on.

## Reproduction

`sh content/items/command` replays the saved evidence on CPU: it validates `content/items/result/summary.json` and recomputes the comparison. For a live reproduction, apply PR #83 to fork fd490bb5, use the sanitized command and environment in `content/items/result/raw/server-1.txt` with `SGLANG_OPT_SPF_RANK_REUSE=1`, run control and candidate on the same GPU with a fresh server each and a replicate, repeat both with `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1` for the time split, and gate with real acceptance. Steps: [native evidence record](content/README.md).

## Limitations

The gain is about one same-configuration FAST spread (the two candidate runs differ by 1.37 %) and rests on one control run plus the decode token rate and the device-timer split. The in-place prompt match alone (its first end-to-end gain did not replicate) and transfers to smaller host pools (single candidate runs) had no real-acceptance gate and are withheld; the ranking cost grows with the waiting queue, so the gain is established only at this queue depth and at HiCache 450 GB (about 1.7 times a per-GPU host-memory budget of 264.98 GB on the measured node). The measured runs used an internal pre-rename flag name; PR #83 equals the measured server files by sha256 after the rename and was not itself run on a GPU.

## Evidence

- [Native evidence record](content/README.md)
- [Result summary](content/items/result/summary.json)
- Client result files: [r61c, control](content/items/result/raw/run-1.json), [r69a, candidate](content/items/result/raw/run-2.json), [r69b, candidate replicate](content/items/result/raw/run-3.json)
- [Sanitized server command and environment](content/items/result/raw/server-1.txt)
- [Original source and publication inventory](SOURCE.json)
