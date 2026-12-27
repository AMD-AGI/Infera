# PP4 x TP1 prefill instead of TP4/DP4-attention prefill

Only correctness-qualified positive effects and the controls needed to interpret them.

This branch covers one structural change to the prefill leg of a PD-disaggregated deployment, plus the knobs and pitfalls that came with it. The 4-GPU prefill instance was switched from TP4 with DP4 attention (DPA, one KV pool and one scheduler per rank, plus OffloaderV2 weight offload) to a single pipeline-parallel instance: TP1 x PP4, stage k on GPU k, layer partition 20/20/20/18, chunk and max-prefill-tokens 8192.


The measured stack bundled PP4 with changes to prefill MTP, scheduling, cache policy and memory. The native check applies to the baseline PP4 integration. No isolated PP4 versus TP gain was established.

## Source and conditions

Original recorded handoff: `prefill-pp4-tp1`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

- [Qualified source experience prefill-pipeline-parallelism-prefill-parallelism-02](../../../../../../graph/routes/prefill-pipeline-parallelism.json). Reading config.hidden_size let non-embedding PP stages start. Second-hand PP4 with prefill MTP, HiCache off, C64, before async depth or communication overlap: GSM8K strict/flexible 0.9674/0.9682 over 1,319 prompts and median native acceptance 4.55. Scope: deployment enablement. Source locator: line:167 (prefill-parallelism-02).

## Procedure

The C64 PP4 prefill MTP gate was second-hand. With HiCache disabled the teammate measured strict/flexible GSM8K 0.9674/0.9682 over 1,319 prompts and median real acceptance 4.55. The comparison TP4/DPA result was 0.9697. Async depth and communication overlap need independent long chunked prompts to catch premature KV access.

Knobs of the switch itself (prefill only; see `items/command`):

| knob | value used | note |
|---|---|---|
| `--tp-size 1 --pp-size 4` | one 4-GPU instance | stage k = GPU k |
| `SGLANG_PP_LAYER_PARTITION` | `20,20,20,18` | last stage also holds the LM head and the MTP (NextN) draft layer, so it takes 2 fewer layers (from a GB300 Dynamo+SGLang recipe) |
| `--chunked-prefill-size` / `--max-prefill-tokens` | `8192` / `8192` | used in this deployment |
| `--disable-overlap-schedule` | set | redundant: SGLang forces the overlap scheduler off for pp > 1 |
| `--mem-fraction-static` | `0.88` | 52-67 GB per GPU still free after KV allocation |
| `--max-running-requests` | `256` | |
| `--schedule-policy shortest-prefill-first` | set (in the same bundle) | bundled scheduling setting |
| HiCache | `--enable-hierarchical-cache --hicache-size 250` (or 260) `--hicache-write-policy write_back --hicache-mem-layout page_first` | bundled cache setting |
| EAGLE flags on the prefill | same as the decode | required (`prefill-mtp-seed`) |
| OffloaderV2 args | removed | `--offload-group-size/-num-in-group/-prefetch-step/-mode` |
| model patch | read `config.hidden_size` instead of `embed_tokens.embedding_dim` | `items/code/pp-hidden-size.patch` |
| router | DP-rank affinity OFF (`PD_DP_RANK_AFFINITY=0` / router env `INFERA_PD_DP_RANK_AFFINITY=false`) | one prefill DP rank |
| scoring | per-GPU denominator must count tp*pp | `items/code/per-gpu-denominator.md` |

Procedure (a suggested order, not a checklist; the switch costs a model port plus several GPU runs, so start
with the cheap analysis in "Open directions"):
0. Analysis before any GPU run: read the existing run's prefill queue time, per-rank load and decode slack, read the
   PP code paths named in "Open directions", and search upstream for known PP + disaggregation issues. Go ahead only
   if the data points at prefill queueing with uneven rank load and the decode has slack.
1. Measure the TP/DPA prefill reference at the operating concurrency: prefill queue p50/p90, per-rank prefill load
   and queue, TTFT p50/p90, decode KV usage and prealloc waits, and the ISL of the mix.
2. Port the model to PP. Starting the PP instance once without HiCache makes teardown faster while debugging; look
   for AttributeErrors on non-first stages, and read the per-stage `KV Cache is allocated ... KV size` and
   `available_gpu_mem` lines (the most-loaded stage sets the pool size).
3. Harness: router affinity off, and the per-GPU denominator counts tp*pp (the GLM-5.2 check printed
   `PREFILL_TP=4`); take the deployment shape from the launch command rather than the result JSON. These protect
   the score's correctness; other bookkeeping can stay light.
4. Correctness with real acceptance (simulated acceptance says nothing about output): a cold long prompt, a
   GSM8K-style probe, and prompts longer than the chunk size. On GLM-5.2 PP4 passed GSM8K 0.9674 / 0.9682
   (teammate) before any async or overlap knob was added.
5. Perf run at the same concurrency, then a concurrency sweep; a PP prefill moves the saturation point.
6. Keep it if the gain clears the noise band (about +-1 % here) or the prefill queue / TTFT tail collapses with a
   neutral score, and check the gain is not just a lighter mix (closed-loop ISL falls as concurrency rises). If
   several PP knobs in a row land inside the noise band, step back to the structural options in "Open directions".

## Applicability

Measured on GLM-5.2-MXFP4 (MoE with 256 routed experts, DSA, MLA latent KV, EAGLE MTP, fp8_e4m3 KV) on MI355X in a cross-node PD deployment with Mooncake RDMA, using one 4-GPU TP1 x PP4 prefill instance (partition 20/20/20/18, chunk 8192) on SGLang v0.5.22-based ROCm images and the closed-loop AgentX mix (mean ISL about 110-130k). The qualified evidence is deployment enablement: the `config.hidden_size` fix lets non-first stages start, and a second-hand native gate passed at C64 with prefill MTP and HiCache off, before async depth or communication overlap were added. Use it when a DP-attention prefill queues for seconds with uneven rank load while the decode has slack; PP4 alone and PP versus a plain-TP prefill were never isolated.

## Watch out

1. Attribution is bundled: the measured PP4 stack also changed shortest-prefill-first scheduling, HiCache `write_back`, OffloaderV2 removal, prefill and decode memory and running caps, and a decode `empty_cache` patch, and the teammate comparison also carried prefill MTP. Do not quote any stack delta as the effect of PP alone.
2. PP buys throughput, not latency: SGLang does not pipeline one request's chunks across stages (`#inflight-req: 1`), so an isolated long cold request was much slower on PP4 than on TP4/DPA (teammate, second-hand). Under light load or for TTFT-sensitive long first turns PP4 can lose.
3. One PP4 instance has a prefill capacity ceiling, and under long cached context it processed far fewer new tokens per second than on cold prompts (teammate, second-hand). Size prefill capacity under the real cached context, not on cold prompts.
4. `--pp-async-batch-depth 1` and `SGLANG_PP_COMM_OVERLAP=1` both exposed a PP chunk-KV race: a non-final chunk's KV is RDMA-read before its stage forward finishes. Simulated-acceptance runs and a GSM8K score that reads only the last number miss it; apply the v3 chunk-wait patch (see the `pp-chunk-wait-native-gate` Handoff) and gate with real acceptance and prompts longer than the chunk size at concurrency 1 and 64.
5. Port the model with HiCache off: non-first stages crashed on `self.embed_tokens.embedding_dim` (`PPMissingLayer`), so read sizes from the config (`items/code/pp-hidden-size.patch`). With HiCache on, pinned host pools made VRAM release take 10-65 minutes after each teardown.
6. With one PP prefill DP rank, router DP-rank affinity pins every request to decode rank 0 (or returns 503 on a DP1 DCP decode), and the per-GPU denominator counted only TP (total/5 instead of total/8). Turn affinity off and confirm it in the router startup config line, and read the shape from the launch command because the result JSON still labels the prefill TP4/PP1.
7. Generic flags can be silently overridden: the overlap scheduler is forced off and `prefill_complete` allocation is rejected for pp > 1. Chunk size matters under PP: 8192 was kept while 4096 and 16384 were each rejected, and the 19/19/20/20 layer rebalance did not help.
8. ROCm traces on PP ranks give impossible kernel totals, so use per-step medians and clip kernel ends. In the closed loop the mean ISL falls as concurrency rises, so part of a higher score at higher concurrency is a lighter mix.
