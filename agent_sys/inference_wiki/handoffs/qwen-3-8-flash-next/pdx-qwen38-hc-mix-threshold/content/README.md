# Hyper-connection mix threshold 256 for decode rows on MI455X

## Purpose

Record why the hyper-connection (HC) mix dispatch threshold of the SGLang build used for Qwen3.8-Flash-Next on MI455X (gfx1250) was lowered from 2048 to 256 rows, how the compiled module a container already holds sets the size of the gain, and the gated end-to-end result at client concurrency 192.

## Tree position

- Parent: `qwen-3-8-flash-next`.
- Children: none.
- Edges: none in this public projection. The control arm is the checkpoint-level-3 configuration of [Hybrid cache checkpoint level 3 against stranded prefix KV](../../pdx-qwen38-checkpoint-level3/README.md).

## Propose reason

**Observed.** A served torch-profiler capture at c192 on the checkpoint-level-3 reference (three 200-step windows) put the HC family at 19.9 % of served GPU time. HC took 27.7 % of a VERIFY step at decode bucket 192 (9.06 of 32.7 ms), and the inductor mix-down template `triton_tem_fused_div_mm_silu_t_0` was the largest hyper-connection kernel (7.6 % of all compute; only the GDN ReplaySSM state commit, at 8.0 %, was larger). A code read of `GatedResidual.mix` in `python/sglang/srt/layers/hyperconnection.py` of the pinned tree showed the dispatch on gfx1250: rows <= 64 use `hc_mix_twopass`, rows >= `_HIP_PREFILL_MIX_MIN_ROWS` = 2048 use `hc_mix_prefill` (a hipBLASLt mix-down, two elementwise kernels for the 1/4 scale and SiLU, and one fused Triton kernel for mix-up, sigmoid, multiply and mean), and every row count in between runs `torch.compile(_mix_compute)`. That middle range holds every VERIFY and draft-extend step (672-768 rows at decode buckets 168-192), the draft-decode mixes (168-192 rows) and small EXTEND chunks. The image exports `TORCHINDUCTOR_MAX_AUTOTUNE=1`, so the GEMM lowering of that region is an autotune outcome; the constant's code comment cites timings measured on a different accelerator.

**Competing explanations.**

1. The threshold is mis-set for gfx1250: `hc_mix_prefill` beats the compiled lowering at decode row counts.
2. The cost is one unlucky autotune outcome: a better compiled module would close most of the gap without a dispatch change.
3. A per-call saving would not reach the AgentX score, because HC is off the critical path or another stage absorbs it.

**Controls that separate them.**

- An in-process A/B of the mix implementations at served row counts, each arm in a fresh process with its own inductor cache, with each arm's error against an fp32 reference. This separates 1 from 2 at op level.
- A read of the container's inductor FX-graph cache to find which compiled module each process loaded, and replays of the modules found. This sizes 2.
- An end-to-end A/B on one GPU in which the threshold is the only change, read with two signals (score; ITL and server decode token rate), a replicate pair on other GPUs, and an in-model whole-step timing. This tests 3.
- A real-acceptance GSM8K gate on the candidate stack.

## How to run

Run `sh items/command` from this content directory with Python and `jsonschema` installed. It validates `items/result/summary.json` and recomputes both comparisons on the CPU; it does not drive a GPU.

Historical GPU procedure:

1. Engine trees: the control is the pinned SGLang tree described in the [recorded environment](items/env/environment.md). The candidate changes only `_HIP_PREFILL_MIX_MIN_ROWS` in `python/sglang/srt/layers/hyperconnection.py` from 2048 to 256; the experiment added `import os` and read the value from a local environment variable (`<local knob>`, default 2048).
2. Serve with [the recorded command](items/result/raw/server-1.txt) (identical in both arms) and [the recorded environment](items/result/raw/server-1.env.txt), a fresh server per point, and run the InferenceX AgentX FAST client at concurrency 192 with simulated acceptance 2.32.
3. Run the two arms one after the other on the same GPU and replicate both on other GPUs of the same node and container.
4. Gate: InferenceX lm-eval GSM8K chat, 5-shot, temperature 0, concurrency 192, real MTP acceptance, on the candidate stack.
5. Microbenchmark: time each mix implementation in its own process with its own inductor cache at the served row counts (HIP-graph replays of 10 calls) and record the error of each against an fp32 reference.
6. Before comparing nodes or containers, record which compiled module serves the rows below the threshold: profile one decode iteration and read the mix-down per-call time of the draft-decode mixes (168-192 rows), or list the inductor FX-cache entries and their write times in the container.

## Result

On one GPU the threshold change raised the score by 4.59 % (385,127.39 to 402,807.70 AgentX tok/s/GPU); the replicated pairs gained 4.68 % with within-pair spreads of 0.12 % (control) and 0.06 % (candidate). The second signals moved with the score on the same GPU: ITL p50 36.64 to 33.35 ms, server decode throughput 4,385 to 4,646 tok/s (+5.96 %, derived), QPS 4.729 to 4.904, TTFT p50 0.718 to 0.610 s, and successful requests 5,797 to 6,024. The mean simulated acceptance length was 2.319 and 2.318.

The table uses AgentX total tok/s/GPU (InferenceX `tput_per_gpu`) under the FAST protocol. Run values, sources and locators are in `items/result/summary.json`; the raw client results are `items/result/raw/run-1.json` to `run-4.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `hc256-same-gpu` | 385,127.39 (1) | 402,807.70 (1) | +4.59% | matched | node-c/gpu3, sequential; server command byte-identical; environment differs only by the threshold variable. |
| `hc256-pair-vs-lv3-pair` | 384,895.44 (2) | 402,925.15 (2) | +4.68% | directional | Same node, GPU sets 1+3 vs 3+0. |

Boundary note: a run of the same candidate on another node is not used as evidence, because node, concurrent load and compiled module all differed there.

**Op level.** In-process A/B on node-c, HIP-graph replays, microseconds per mix call (warm):

| rows | 160 | 192 | 256 | 320 | 384 | 448 | 512 | 640 | 704 | 768 | 1024 | 1536 | 2047 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| compiled, autotuned | 38.3 | 41.2 | 37.5 | 38.7 | 42.0 | 70.7 | 72.0 | 77.8 | 73.2 | 75.0 | 63.8 | 108.3 | 103.3 |
| `hc_mix_prefill` | 38.5 | 40.0 | 32.0 | 25.3 | 35.6 | 31.7 | 27.0 | 28.9 | 29.2 | 30.4 | 33.1 | 40.2 | 52.7 |

Both paths have the same error against fp32 (max abs about 4e-3, rel 1.7e-3) at every row count, including 513, 999 and 2047.

**Compiled modules.** The served module differs by container. The first process that compiles the dynamic-shape mix graph in a container writes the module, with that process's second shape as the autotune hint; later processes with the same graph key load it from the inductor cache instead of autotuning (read from the cache entries and their write times; no process logged which entry it hit). Replays per mix call:

| Module | Written by | Autotune hint (rows) | 768 rows | 192 rows |
|---|---|---:|---:|---:|
| A | first server process in the node-c container (loaded by both end-to-end arms, inferred) | 1536 | 76.5 us | 69.3 us |
| B | an in-process engine run in the same container (different graph key) | 768 | 53.8 us | 46.6 us |
| C | the first threshold-256 server in another node's container | 224 | 54.0 us | 46.1 us |
| `hc_mix_prefill` (not compiled) | none | none | 36.2 us | not used below 256 |

Kernel names are identical across modules, so only the per-call time shows which one ran. These replays use 97 calls per graph with distinct real weights and distinct activation buffers; the op-level table above replays 10 calls on one input with random weights, and its values are lower (a method difference, inferred).

**In-model.** An in-process engine timing on node-c (simulated acceptance 2.32, graph mode, decode bucket 192): whole step p50 42.18 to 39.53 ms; HC mix per call at 768 rows 55.7 to 27.9 us, 2.7 ms less per VERIFY step. That process's baseline module was a module-B-like one, not module A.

**Correctness gate.** InferenceX lm-eval GSM8K chat (5-shot, temperature 0, concurrency 192, real MTP acceptance) on the exact candidate stack (control tree plus the threshold change at 256, checkpoint level 3, HiCache 450 GB): 0.9818 +- 0.0037 with strict and flexible extraction; the pass mark is 0.90. The throughput runs use simulated acceptance 2.32 (correctness status `mixed`).

**Protocol boundary.** All scores are InferenceX AgentX FAST (1,200 s window, one warmup per lane) with simulated MTP acceptance 2.32 for timing; they are not comparable with official 3,600 s results.

## Environment

See the [recorded environment](items/env/environment.md) for image, model, trace, harness, engine trees and the node alias. All AgentX rows share one regime: FAST (1,200 s window, one warmup per lane), simulated acceptance 2.32, fresh server per point, client concurrency 192, `--max-running-requests 192`.

## Watch out

1. **The gain depends on the module the container already holds.** Both end-to-end arms ran in a container whose dynamic-shape entry was module A, the slowest observed (76.5 us per mix at 768 rows); that both loaded it is inferred from the cache entries, which show module A written before either arm started. The workset replay estimate of the VERIFY saving is 3.91 ms per step against module A and about 1.7 ms against a module-B-like module; the in-model timing measured 2.7 ms against a module-B-like module (the replay and in-model numbers were not reconciled). No end-to-end A/B ran in a container that serves module B or C.
2. **Container history decides that module.** Record the module before comparing nodes or containers (Result, Compiled modules), and do not clear or swap the served inductor cache mid-campaign without recording it. Why server processes and in-process engine runs computed different graph keys was not established.
3. **Rows 65-255 stay on the compiled module.** A lower threshold was not adopted: `hc_mix_prefill` is 3.0 us slower than the best compiled module at 184 rows and 0.9 us slower at 192 rows (its hipBLASLt down GEMM takes about 31 us there), the hipBLASLt solution at 168 rows varied between runs (29.1 vs 47.4 us), and against module A it is 20-38 us faster at every row count. Threshold 65, or a tuned solution for the 320 x 10240 down GEMM at M 184-192, is open.
4. **One run per arm in the matched pair.** The two arms ran one after the other on one GPU; the replicate pair on other GPUs reproduced the gain. Identical configurations on node-c at c192 repeated within 0.06-0.12 %, but two runs of an earlier reference at the KV-full edge on another node differed by 5.5 %, so this tight spread does not carry to other operating points.
5. **Gate scope.** The GSM8K gate runs the VERIFY rows where the dispatch changed, with real acceptance, but no long-context check ran on this exact stack.
6. **Check that the threshold reaches the server process.** In this campaign the first two submissions passed the variable under a name that the local launcher filters out and exited before server start; they were resubmitted. Confirm the value in the recorded server environment of every run.
7. **Old dispatch.** On the later fork head 0c57aa3e62 (fork PRs #67, #69 and #70) this dispatch was replaced and the threshold change is superseded; its effect on later heads was not measured. An upstream form would be a per-architecture threshold, not an environment variable.

## Feed back

- **Disposition:** kept on 2026-12-22. The candidate configuration became the reference for the following runs of the campaign on this tree.
- **Confidence:** high for this stack and this baseline module. A matched same-GPU pair, a replicated pair on other GPUs, two end-to-end signals, an op-level A/B with equal numerics and an in-model step timing agree. The end-to-end magnitude holds only against module A (Watch out 1).
- **Transfer:** any SGLang build on gfx1250 whose HC mix sends decode row counts to an autotuned `torch.compile` region; check the dispatch constant and the container's compiled module first.
- **Next discriminator:** an end-to-end A/B in a container that serves module B or C (or with the module pinned), and a tuned hipBLASLt down-GEMM solution at M 184-192 to decide between thresholds 65 and 256.

## Sources

The original files, their SHA-256 digests and the publication transformations are listed in the [source manifest](../SOURCE.json). Each run's source path, locator and original digest are in `items/result/summary.json`.
