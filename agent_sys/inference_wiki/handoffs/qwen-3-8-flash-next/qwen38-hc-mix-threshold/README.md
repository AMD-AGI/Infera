# Qwen3.8-Flash-Next SGLang hyper-connection mix threshold 256 for decode rows on MI455X

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:d` `bottleneck:kernel` `method:ab` `method:profiling` `method:per-operator` `main-kernel:hyper-connection`

**Primary evidence** [Native evidence record](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

On gfx1250 the SGLang build used for Qwen3.8-Flash-Next sent every hyper-connection (HC) mix with 65-2047 rows, including all VERIFY and draft-extend steps (672-768 rows at decode buckets 168-192), to an autotuned `torch.compile` region. This record keeps the matched end-to-end A/B that lowered the `hc_mix_prefill` threshold from 2048 to 256 rows, the op-level and in-model measurements behind it, and the diagnosis that the compiled module a container already holds sets the size of the gain.

## Run and environment

SGLang, one aggregated TP1 instance per AMD Instinct MI455X GPU (gfx1250), model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8@bd6e49d9`, image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220` (digest in the environment record). Control: SGLang fork branch `mi455_qwen38` at 5dbbffb024 with page-grid QSA continuation cuts, checkpoint level 3 with per-path cap 2, HiCache 450 GB, NEXTN MTP 3/1/4. Candidate: the same plus `_HIP_PREFILL_MIX_MIN_ROWS` = 256 in `python/sglang/srt/layers/hyperconnection.py` (read from a local environment variable in the experiment). InferenceX AgentX FAST (1,200 s window, one warmup per lane) at client concurrency 192 and `--max-running-requests 192`, fresh server per point, simulated MTP acceptance 2.32 for timing, all runs on GPUs of one shared 4-GPU node (node-c).

## Results

- `hc256-same-gpu` (matched: same GPU, sequential, byte-identical server command, environment differs only by the threshold variable): 385,127.39 to 402,807.70 AgentX tok/s/GPU, +4.59 %.
- `hc256-pair-vs-lv3-pair` (directional: same node, GPU sets 1+3 vs 3+0): 384,895.44 to 402,925.15, +4.68 %; within-pair spreads 0.12 % and 0.06 %.
- Second signals on the matched pair: ITL p50 36.64 to 33.35 ms, server decode throughput 4,385 to 4,646 tok/s (+5.96 %, derived), QPS 4.729 to 4.904, TTFT p50 0.718 to 0.610 s; mean simulated acceptance length 2.319 and 2.318.
- Op level (in-process, HIP-graph replays, equal error against fp32 of max abs about 4e-3): `hc_mix_prefill` 30.4 us vs 75.0 us for the autotuned compiled path at 768 rows, and faster at every measured row count from 256 to 2047.
- In-model step timing (decode bucket 192, simulated acceptance 2.32): whole step p50 42.18 to 39.53 ms; HC mix per call at 768 rows 55.7 to 27.9 us.
- Correctness: real-acceptance InferenceX lm-eval GSM8K chat (5-shot, concurrency 192) on the exact candidate stack, 0.9818 +- 0.0037 strict and flexible (pass mark 0.90).
- Protocol boundary: FAST 1,200 s with one warmup per lane and simulated acceptance 2.32 for timing; not comparable with official 3,600 s results.

## Reproduction

`sh content/items/command` revalidates the structured result and recomputes both deltas on the CPU. To reproduce on a GPU, serve the recorded command in `content/items/result/raw/server-1.txt` with the environment in `server-1.env.txt`, change only the threshold constant (2048 to 256), run both arms one after the other on one GPU in one container, and gate the candidate with the GSM8K chat evaluation under real acceptance. Before comparing nodes or containers, record which compiled module serves the rows below the threshold (per-call mix-down time in a decode profile, or the inductor FX-cache entries); the steps are in the native evidence record.

## Limitations

The end-to-end gain was measured in a container whose compiled module for the mix was the slowest observed (inferred from its cache entries); against faster modules the replay estimate of the VERIFY saving drops from 3.91 to about 1.7 ms per step, and no end-to-end A/B ran there. The matched pair has one run per arm; a replicate pair on other GPUs agrees. Rows 65-255 stay on the compiled path, where `hc_mix_prefill` is not faster than the best compiled module at 184-192 rows. The gate covers the changed VERIFY rows with short GSM8K prompts; no long-context check ran on this exact stack. A same-candidate run on another node is not used, because node, load and compiled module differed. Later fork heads replaced this dispatch, so the threshold change is superseded there. KFD queue-eviction shares were not recorded for these runs; the second signal (ITL and decode throughput) is the guard against an eviction artifact.

## Evidence

- [Native evidence record](content/README.md)
- [Structured result](content/items/result/summary.json)
- [Recorded environment](content/items/env/environment.md)
- [Source manifest](SOURCE.json)
