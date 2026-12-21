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

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.
