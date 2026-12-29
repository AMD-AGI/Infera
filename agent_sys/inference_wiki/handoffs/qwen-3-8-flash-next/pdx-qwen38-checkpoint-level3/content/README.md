# Hybrid cache checkpoint level 3 against stranded prefix KV on MI455X

## Purpose

Record how the c192 prefix-cache shortfall of Qwen3.8-Flash-Next on MI455X was traced to KV that stays cached without a usable recurrent-state checkpoint, and the checkpoint-level change, with an explicit per-path state cap, that reduced it.

## Tree position

- Parent: `qwen-3-8-flash-next`.
- Children: none.
- Edges: none in this public projection. The level-3 configuration recorded here is the control arm of [Hyper-connection mix threshold 256 for decode rows on MI455X](../../pdx-qwen38-hc-mix-threshold/README.md).

## Propose reason

**Observed.** On an earlier reference at c192 the prefill computed 33 % more tokens than the trace's theoretical prefix hits allow, and 209 requests that received zero cached tokens despite a theoretical hit carried 89 % of that excess. For this hybrid model a cached prefix can be resumed only where the radix tree holds a recurrent-state checkpoint at or before the matched depth; KV alone is not enough. In the pinned tree the help text of `--hybrid-cache-checkpoints-level` (`python/sglang/srt/arg_groups/fields/exec_.py`, lines 625-636 at 5dbbffb024) defines level 2, the default, as checkpoints at branching points and request ends only, with a soft cap of one state per path, and level 3 as checkpoints at every prefill chunk and decode tracking boundary. The cap the tree enforces is the explicit `--mamba-max-states-per-path` value, else 1 below level 3, else no cap (`mamba_path_state_cap_of`, `python/sglang/srt/arg_groups/overrides.py`, lines 282-286). The reference set `--mamba-max-states-per-path 2`.

**Competing explanations.**

1. Evicted: the KV itself was gone from the device pool (19.08M tokens) and the HiCache host pool (about 25.05M tokens, full at the end of a run).
2. Stranded: the KV was still cached, but no recurrent state existed at or before the matched depth.

**Control that separates them.** A log-only line at each admission match records, per request, the full-KV hit and the device and host recurrent-state-usable prefix. Joining it to the client records and to the trace's theoretical prefix hit splits the shortfall into evicted = theory - KV hit and stranded = KV hit - usable prefix. A first, partial diagnostic window on node-a (16 minutes of server log; the run ended before it was scored) showed 10.93M of 35.99M computed tokens stranded, including 210-252k-token prompts fully in KV with usable prefix 0. The checkpoint-placement lever, `--hybrid-cache-checkpoints-level 3`, was then run on node-c concurrently with a level-2 control and judged by stranded tokens per input token and by score.

## How to run

Run `sh items/command` from this content directory with Python and `jsonschema` installed. It validates `items/result/summary.json` and recomputes both comparisons on the CPU; it does not drive a GPU.

Historical GPU procedure:

1. Control: the reference command at level 2 with an explicit `--mamba-max-states-per-path 2`. Candidate: the same plus `--hybrid-cache-checkpoints-level 3` ([recorded candidate command](items/result/raw/server-1.txt), [recorded candidate environment](items/result/raw/server-1.env.txt)). One fresh server per point, InferenceX AgentX FAST at concurrency 192, simulated acceptance 2.32.
2. Run the two arms concurrently on two GPUs of one node and container, or better one after the other on one GPU, and replicate both arms.
3. Shortfall split: add a log-only line after `match_kv_cache` in `init_next_round_input` (`python/sglang/srt/managers/req.py`) that prints per request the key tokens, the full-KV hit, the device and host recurrent-state-usable prefix and the branching depth whenever the match changes; keep the last line per request (the admitted match); join it to the client's per-request export by request id, else by input length and time; take the theoretical prefix hit per request from the benchmark's dataset manifest. Report evicted = theory - KV hit and stranded = KV hit - (device + host usable prefix) per input token for every arm, not only the score.
4. Gate the stack with real-acceptance GSM8K chat, and add a long-context needle test, whose prompts span several prefill chunks.

## Result

The level-3 arm scored 4.79 % above the concurrent level-2 control on the same node (367,074.16 to 384,663.49 AgentX tok/s/GPU; different GPUs, so directional); its replicate on a third GPU scored 385,127.39 (pair mean +4.85 %, pair spread 0.12 %). The mechanism signal moved the same way: stranded tokens fell from 12.54M (2.81 % of input) to 8.44M (1.80 %, -36 %), the shortfall against theory from 15.28M to 9.98M and server prefill new tokens from 67.20M to 59.30M (-11.8 %, derived), while QPS rose from 4.539 to 4.719 and TTFT p50 fell from 1.116 to 0.707 s.

The table uses AgentX total tok/s/GPU (InferenceX `tput_per_gpu`) under the FAST protocol. Run values, sources and locators are in `items/result/summary.json`; the raw client results are `items/result/raw/run-1.json` to `run-3.json`.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `level3-concurrent-pair` | 367,074.16 (1) | 384,663.49 (1) | +4.79% | directional | node-c GPU 0 vs GPU 1, concurrent; only the level flag differs. |
| `level3-pair-vs-level2` | 367,074.16 (1) | 384,895.44 (2) | +4.85% | directional | Adds the GPU 3 replicate (not concurrent); control not replicated. |

Shortfall split from the admission-match join (millions of tokens; 20-23 requests per run were not joined):

| Run | Level / cap | Input | Shortfall vs theory | Evicted | Stranded | Stranded / input | Zero-hit requests with theory > 0 |
|---|---|---:|---:|---:|---:|---:|---:|
| Control | 2 / 2 | 446.2 | 15.28 | 2.74 | 12.54 | 2.81 % | 186 |
| Candidate A | 3 / 2 | 468.1 | 9.98 | 1.54 | 8.44 | 1.80 % | 130 |
| Candidate B | 3 / 2 | 468.8 | 10.86 | 1.56 | 9.30 | 1.98 % | 132 |

The stranded/input column is derived from the join's totals. In the control, 82 % of the shortfall was stranded (12.54 of 15.28M, derived). Pool facts (replicate boot and end-of-run metrics): device KV 19,080,832 fp8 tokens and 960 device recurrent-state slots (SSM 50.68 GB, conv 1.98 GB); at the end the host pool held 25,044,800 of 25,046,720 KV tokens and 1,472 of 1,593 recurrent states.

**Correctness.** No gate isolates level 3. Two real-acceptance gates ran on stacks that contain it with cap 2. The first is the level-3 stack plus the hyper-connection threshold change of the linked record: InferenceX lm-eval GSM8K chat, 5-shot, concurrency 192, 0.9818 +- 0.0037 with strict and flexible extraction. The second is a later reference stack (another engine revision with further local changes) that kept level 3 and cap 2: GSM8K 0.9780 strict / 0.9773 flexible and needle 50/50 from 16k to 200k tokens. The pass mark is 0.90. The throughput runs use simulated acceptance 2.32 (correctness status `mixed`).

**Protocol boundary.** All scores are InferenceX AgentX FAST (1,200 s window, one warmup per lane) with simulated MTP acceptance 2.32 for timing; they are not comparable with official 3,600 s results.

## Environment

See the [recorded environment](items/env/environment.md) for image, model, trace, harness, engine tree, cache configuration and node aliases. All AgentX rows share one regime: FAST (1,200 s window, one warmup per lane), simulated acceptance 2.32, fresh server per point, client concurrency 192, `--max-running-requests 192`.

## Watch out

1. **No matched level-2/level-3 pair exists.** The control ran on GPU 0 and the level-3 runs on GPUs 1 and 3; the headline pair ran concurrently (client windows started 44 s apart) and the level-2 control was not replicated. Identical configurations on node-c repeated within 0.06-0.19 % at c192, small against +4.8 %, but two runs of an earlier reference at the KV-full edge on another node differed by 5.5 %.
2. **The explicit cap is part of the setting.** `--mamba-max-states-per-path 2` overrides level 3's default of no cap. Level 3 without it lowered the score in this workload and is not admitted, and a cap of 1 instead of 2 on a later stack was neutral. A launcher that omits an empty cap value silently changes the cap; the campaign's launcher passed the flag only when a value was set.
3. **Level 3 reduced stranded KV but did not remove it.** After level 3, 8.44 of the remaining 9.98M shortfall (85 %, derived) was still stranded. A later analysis at c288 on a later stack traced the residual misses to the cap pruning the shallowest states first (the cap also counts and frees host copies, `_init_mamba_path_cap_counts_host` in `python/sglang/srt/mem_cache/unified_radix_cache.py`), and to later turns diverging inside the previous single-chunk extend. Which loss path produced the remaining stranded tokens here was not separated.
4. **Shared compiled module.** The control was the container's cold start (ready after 765 s) and, by the write time, the process that wrote the container's compiled hyper-connection module; the level-3 server started 51 s after that write and would load the same module (inferred from the times). Compare levels only within one container.
5. **Correctness scope.** No gate is shown to resume a request from a chunk-boundary checkpoint. GSM8K 5-shot prompts are far shorter than the 16,384-token prefill chunk, so they create no intermediate chunk-boundary states (inferred from the task format); the needle prompts span chunks but are single-turn. Level 3 publishes a state at every chunk end, so it relies on page-aligned continuation cuts (inferred from a review finding on fork PR #63: with cuts aligned only to the QSA group of 4, a published state can be deeper than its page-rounded radix key). These runs used the page-grid cuts of `pdx-qwen38-qsa-cut-alignment-fix`.
6. **The diagnosis window is partial.** It is a 16-minute server-log window that ended before scoring, without a client export; the splits in the table come from scored runs joined to client records.
7. **Eviction policy is not the lever.** An eviction-policy control at level 2 (`--radix-eviction-policy state_cost`) was neutral and not concurrent with the control; it is not admitted.
8. **The gain is workload-bound.** It was measured at c192, admission 192 and HiCache 450 GB, where stranded KV made up 82 % of the shortfall. Measure the evicted/stranded split before adopting level 3 at another load or cache size; no other load was measured here.

## Feed back

- **Disposition:** kept on 2026-12-22. Level 3 with cap 2 stayed in the later reference stacks of the campaign.
- **Confidence:** medium-high. Two independent signals moved together in a concurrent same-node pair (score and stranded tokens per input token), and a replicate on a third GPU agrees. Missing: a same-GPU pair and a level-2 replicate (Watch out 1).
- **Transfer:** hybrid recurrent-state models on SGLang with long multi-turn prefix reuse and a host cache tier, when the shortfall is mostly stranded; keep an explicit per-path cap and budget the state pools for the extra checkpoints.
- **Next discriminator:** a same-GPU AB/BA of level 2 vs 3 on the current stack with the admission-match split, and a per-request attribution of the residual stranded tokens (cap pruning, unpublished states, state-pool eviction).

## Sources

The original files, their SHA-256 digests and the publication transformations are listed in the [source manifest](../SOURCE.json). Each run's source path, locator and original digest, and the join outputs behind the shortfall split, are in `items/result/summary.json`.
