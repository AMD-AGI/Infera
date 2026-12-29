# Qwen3.8-Flash-Next SGLang hybrid cache checkpoint level 3 against stranded prefix KV on MI455X

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:p` `stage:kv` `bottleneck:cache` `method:cache` `method:hicache` `method:measure-cache-hit` `method:ab`

**Primary evidence** [Native evidence record](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

In aggregated serving of Qwen3.8-Flash-Next on MI455X at client concurrency 192, most of the prefix-cache shortfall was KV that stayed cached without a usable recurrent-state checkpoint (stranded KV), so the prefill recomputed prefixes that were still in the cache. This record keeps the A/B of `--hybrid-cache-checkpoints-level 3`, with an explicit per-path state cap of 2, against the default level 2, and the evicted/stranded split that diagnosed the shortfall.

## Run and environment

SGLang, one aggregated TP1 instance per AMD Instinct MI455X GPU (gfx1250), model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8@bd6e49d9`, image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220` (digest in the environment record), SGLang fork branch `mi455_qwen38` at 5dbbffb024 with page-grid QSA continuation cuts and a log-only admission-match line. Cache configuration: device KV 19.08M fp8 tokens at page 64, 960 device recurrent-state slots, HiCache 450 GB (`SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`), `--mamba-max-states-per-path 2`, prefill chunk 16,384; NEXTN MTP 3/1/4. InferenceX AgentX FAST (1,200 s window, one warmup per lane) at client concurrency 192 and `--max-running-requests 192`, fresh server per point, simulated MTP acceptance 2.32 for timing; GPUs 0, 1 and 3 of one shared 4-GPU node (node-c).

## Results

- `level3-concurrent-pair` (directional: concurrent on GPU 0 vs GPU 1 of one node, only the level flag differs): 367,074.16 to 384,663.49 AgentX tok/s/GPU, +4.79 %.
- `level3-pair-vs-level2` (directional: adds the level-3 replicate on GPU 3; the control was not replicated): 367,074.16 to 384,895.44, +4.85 %; level-3 pair spread 0.12 %.
- Mechanism signal from the admission-match join: stranded tokens 12.54M (2.81 % of input) to 8.44M (1.80 %, -36 %); shortfall against the trace's theoretical prefix hit 15.28M to 9.98M; server prefill new tokens 67.20M to 59.30M (-11.8 %, derived); QPS 4.539 to 4.719; TTFT p50 1.116 to 0.707 s.
- Correctness: no gate isolates level 3. Real-acceptance gates on stacks that contain it with cap 2: InferenceX lm-eval GSM8K chat (5-shot, concurrency 192) 0.9818 +- 0.0037 on the level-3 stack plus the hyper-connection threshold change, and GSM8K 0.9780 / 0.9773 with needle 50/50 from 16k to 200k tokens on a later reference stack (pass mark 0.90).
- Protocol boundary: FAST 1,200 s with one warmup per lane and simulated acceptance 2.32 for timing; not comparable with official 3,600 s results.

## Reproduction

`sh content/items/command` revalidates the structured result and recomputes both deltas on the CPU. To reproduce on a GPU, serve the recorded candidate command in `content/items/result/raw/server-1.txt` with the environment in `server-1.env.txt`, drop `--hybrid-cache-checkpoints-level 3` for the control, keep the explicit `--mamba-max-states-per-path 2` in both arms, and run the arms in one container, preferably one after the other on one GPU. Log the admission match per request and join it to the client export and the dataset manifest's theoretical hit to split the shortfall into evicted and stranded tokens per input token; the steps are in the native evidence record. Gate the stack with real-acceptance GSM8K and a long-context needle test.

## Limitations

The class is directional: the arms ran on different GPUs and the level-2 control was not replicated, although identical configurations on that node repeated within 0.06-0.19 %. The explicit cap of 2 is part of the qualified setting; level 3 without a cap lowered the score in this workload and is not admitted, and a cap of 1 on a later stack was neutral and is not admitted either. The gain was measured where stranded KV made up 82 % of the shortfall (c192, admission 192, HiCache 450 GB), and 85 % of the remaining shortfall was still stranded after the change. No gate is shown to resume a request from a chunk-boundary checkpoint, and level 3 relies on page-aligned continuation cuts (inferred from a review finding on the fork). An eviction-policy control was neutral and is not admitted. KFD queue-eviction shares were not recorded for these runs; the second signal (stranded tokens per input token) is the guard against an eviction artifact.

## Evidence

- [Native evidence record](content/README.md)
- [Structured result](content/items/result/summary.json)
- [Recorded environment](content/items/env/environment.md)
- [Source manifest](SOURCE.json)
