# Best shape: 4+4 PP4xTP1 prefill + TP4/DPA4 EAGLE decode, cross-node

## Purpose

This node is the deployment shape that carried the GLM-5.2 PD AgentX campaign from 37.4k to 48.2k tok/s/chip: **one
prefill instance on 4 GPUs of node A (pipeline parallel PP4 x TP1) and one decode instance on 4 GPUs of node B
(TP4 with DP4 attention, EP1, EAGLE/NextN MTP), KV moved cross-node by Mooncake over RDMA, an 8-GPU denominator.**

Transferability: **[specific shape, agnostic recipe]**. The exact split (4+4, layer partition 20/20/20/18, chunk 8192,
decode memory 0.95, C104) is GLM-5.2-on-MI355X specific. What transfers:

- the sizing arithmetic (estimate each leg's ceiling, pick the smallest P:D split where neither leg idles at the target
  concurrency),
- the reproduce-then-stack procedure (reproduce the strongest known recipe on your own nodes to within noise, then add one
  variable at a time against a named reference, ordered by the measured limiter),
- the observation that the leg ceilings move: a teammate predicted this shape tops out near C80 / ~37k; after the decode
  step got faster (55.3 -> 42.3 ms) the same 8 GPUs peaked at C104 / 48.2k.

Takeaway for a new model (INFERENCE from the GLM-5.2 measurements below, not a tested rule): for an agentic,
prefix-reuse-heavy workload the prefill computes little new work per request (a teammate measured ~5 % of input tokens
newly computed on this stack, second-hand), so a 1:1 GPU split with a PP prefill and a DP-attention decode with MTP is a
strong first shape. On GLM-5.2 the decode became the limiter at high concurrency (step time and KV capacity, measured at
C96+), and most of the later gain came from decode-step kernels, MTP depth and decode memory, then from a concurrency
re-sweep. Use the shape when one prefill instance has headroom (prefill queue mostly empty) and the decode KV pool of the
smaller decode leg can hold the target concurrency.

## Tree position

- Parent handoff: `deployment-shape` (Deployment shape and topology).
- Child handoffs: none.
- Sub-items covered inline: none are assigned as inline sub-nodes; this README covers the shape recipe, its sizing,
  the reproduction, the stacking table, per-leg state per operating point, and the shape-level traps.
- Cross-links (edges from tree.final.json):
  - `composed-of -> prefill-pp4-tp1` (why the prefill leg is PP4 x TP1, its pitfalls, pp-async depth, PP comm overlap)
  - `composed-of -> decode-dpa-vs-dcp` (why the decode leg is DPA4 and not DCP4)
  - `history -> case-llrepro-48k` (the phase-5 story, 10-23..10-28)
- Related nodes named in the text (not edges): `router-r2-decode-demand`, `kf-decode-overlay`, `mtp-depth`,
  `draft-quantization`, `aiter-gemm-retune`, `decode-mem-fraction`, `concurrency-sweep`, `best-stack-garble`,
  `case-best-stack-llr37`, `case-rejected-ledger`, `gap-analysis-vs-reference`, `transfer-timeouts`.

## How to run

The script `items/command` writes the two engine launches, the router and the benchmark with placeholders, plus the
per-run diagnostics. The steps below are guidance from the GLM-5.2 campaign, not a gate: adapt or skip any step that
does not fit your model, and treat the GLM-5.2 numbers as priors. The warnings that protect correctness (EAGLE flags on
the prefill, simulated acceptance, the garble sources in Watch out) are the parts not to skip. Procedure for a new model:

0. **Analyze before the first costly run** (a shape bring-up costs two nodes for hours). Read the per-leg limits you
   can get without a full run: the PP scheduler loop and KV release path, the decode admission path, the router's
   decode-rank pick, and any upstream issues/PRs on PP prefill, DP-attention decode and MTP with PD (see Open
   directions for the names and the outcomes that make a run unnecessary or decisive). Run the shape when the analysis
   leaves a named question that only an end-to-end run can answer, for example "does the decode KV pool hold the
   target concurrency" or "is the single prefill instance idle at that concurrency".
1. **Size the legs before choosing the shape** (teammate method, second-hand). Estimate a single prefill
   instance's ceiling as `req/s x mean ISL` (GLM-5.2: one PP4 instance ~3.0 req/s x ~130k tokens) and the decode
   ceiling from its step time and KV pool (GLM-5.2: the teammate's estimate was ~44k/GPU with 4 decode GPUs, derivation
   not recorded; measured KV 3,001,920 tokens per rank, ~12.0M total). In a 12-GPU 1P1D (4+8) the prefill is a third of the GPUs, so the single PP4 prefill caps the
   per-GPU score (~30k estimate); dropping to 4 decode GPUs (4+4) raises per-GPU throughput as long as the decode KV
   and step time hold.
2. **Bring up the shape** (all knobs in `items/command`):
   - Prefill: `--tp-size 1 --pp-size 4 --disable-overlap-schedule` (as the kit passes it; whether PP requires it was not
     checked here), `SGLANG_PP_LAYER_PARTITION=20,20,20,18` (kit comment: the last stage also holds the LM head and the
     NextN draft layer, so it takes two fewer layers; the split itself was never varied), `--chunked-prefill-size 8192 --max-prefill-tokens 8192`, `--mem-fraction-static 0.88`,
     `--schedule-policy shortest-prefill-first`, HiCache `--hicache-size 250 --hicache-ratio 1.5
     --hicache-write-policy write_back --hicache-io-backend kernel --hicache-mem-layout page_first`,
     `SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=512`, KV events on (for the KV-aware router).
   - Decode: `--tp-size 4 --dp-size 4 --enable-dp-attention --ep-size 1`, `--mem-fraction-static` 0.92 (kit) ->
     0.95 (best stack), `--max-running-requests 256` (per-rank graph bound 64), `--cuda-graph-max-bs-decode 256`,
     `--tokenizer-worker-num 4`, no KV events.
   - Both legs: same EAGLE flags (the prefill MUST carry the decode's EAGLE flags so the transfer includes draft-layer
     KV), `--kv-cache-dtype fp8_e4m3`, `--dsa-prefill-backend triton --dsa-decode-backend triton`.
   - Router: `--router-policy kv-aware --kv-prefill-overlap-weight 20 --kv-decode-overlap-weight 2
     --session-affinity prefill --pd-prefill-guard-release completion --decode-input-demand on`. The teammate kit does not
     set router DP-rank affinity; our own pre-kit harness set it off because with one prefill DP rank it would pin every
     request to decode DP rank 0 (reasoning in the run script, not measured).
   - Mooncake: all rails visible to every rank, destination-device affinity / destination-local rail on,
     `MC_IB_TIMEOUT=18`, `MC_MAX_MR_SIZE=1073741824`, `MC_DISABLE_HIP_TRANSPORT=1`; disaggregation bootstrap and waiting
     timeouts 1800 s.
3. **Reproduce the reference recipe first** (here: the teammate's 37,310 at C80; ours 37,392, +0.2 %). If your own
   stack is below it, gap-analyze stage by stage (TTFT split into prefill queue / forward / transfer / decode
   pre-allocation wait; TPOT; per-DP-rank request counts) before adding anything.
4. **Stack one variable at a time** on the reproduced base, in the order the measured limiter suggests (here: decode
   step kernels, then prefill PP scheduling, then MTP depth / draft precision / GEMM configs / decode memory).
5. **Re-sweep concurrency after every large step** (here C80 -> C88 -> C96 -> C104; C108 and C112 were worse).
6. **Useful per-run readouts** (pick what answers your current question; the full list is what the campaign
   collected, not a checklist): AgentX score (total tok/s per GPU over all 8 GPUs, cache-hit input included), qps, mean ISL,
   TTFT p50/p90, TPOT, decode step p50, decode KV usage and pre-allocation-wait fraction, decode running per rank,
   prefill PP0 batches/s, KV transfer latency p50/p90, count of 1800-s transfer timeouts.
7. **Decision rule**: keep a change when the score delta exceeds the measured run-to-run spread (here about +-1 %) and
   qps / TTFT / TPOT move consistently; a gain inside the spread is "neutral" and needs a replicate; a score change
   that comes with a mean-ISL change of a similar size is a mix effect, not a result. Before publishing anything, run
   real-acceptance correctness gates (see Watch out). When several one-knob changes in a row land inside the band
   (here the C104 tail: dp-lm-head, local control broadcast, fused indexer, INT4 quick reduce, DP-controller poll),
   re-diagnose the binding leg and consider the structural options in Open directions instead of the next small knob.

## Result

All scores: InferenceX AgentX agentic-coding replay, 3600 s, 10 warm-up requests per lane, one fresh deployment per
point, **simulated MTP acceptance** (3.61 at K5, 2.99 at K3), total tok/s per GPU over 8 GPUs. Evidence class
"experiment" unless marked. Single runs unless a replicate is listed.

**Noise band.** C80: about +-0.9 % (3 runs each of the llr14 and llr21 configs; llr14 vs its replicate 1.6 %). C96
stack: 47,843 / 47,950 (+-0.1 %, 2 runs). C104 stack: 48,713 / 48,103 / 47,795 (mean 48,204, +-1 %, 3 runs).
Overlap-off + custom-AR-off settings (correctness not verified) at C104: 42,186 vs 37,919 (10 % apart, 2 runs).

### Why 4+4 (teammate measurements, second-hand, other nodes, before our reproduction)

| shape | GPUs | point | tok/s/GPU | interactivity p90 | note |
|---|---|---|---|---|---|
| 2P1D (2 x TP4/DPA4 prefill, TP8/DPA8 decode) | 16 | C176 | 35,637 | 35.7 | cold, before prefill MTP flags |
| 4+8 (PP4 prefill, TP8/DPA8 decode) | 12 | C64 / C88 | 27,253 / 29,071 | 66.0 / 50.7 | |
| **4+4 (PP4 prefill, TP4/DPA4 decode)** | 8 | C64 | 32,532 | 48.6 | prefill queue mean 0.25 (10 % of time); decode KV mean 58 % |
| **4+4** | 8 | C80 | **37,310** | 44.3 | decode KV mean / p90 / max 76 / 95 / 99 %; a rank > 0.9 in 45 % of time; up to 25 waiting pre-allocation |
| 2P(PP4)+1D | 16 | C176 | 38,392 | 43.2 | Pareto v1 point |

At equal per-rank load the TP4 and TP8 decode steps were nearly equal (at 12 running per rank 65 / 65 ms). The
teammate's estimate for 4+4 C64 was 38-40k; the measured 32,532 was lower because in closed loop the decode ran
slower than in 4+8 (ITL p50 11.7 -> 18.9 ms), which cut qps (2.45 -> 2.04). His conclusion at the time: the 4+4 ceiling is about C80 / ~37k,
set by decode KV. Note that the 16-GPU 2P(PP4)+1D point (38,392 at C176) was slightly higher per GPU than 4+4 C80; 4+4
was carried forward because it reached a similar per-GPU score with half the GPUs. In the teammate kit's older
v0.5.21-era reference (TP4/DP4 prefills, TP8 decode; second-hand), one prefill instance was enough up to about C88
(1P1D C88 27,453 vs 2P1D C128 26,592 tok/s/GPU), with the prefill saturated at 1P1D C88 (waiting requests in 74 % of
10-s windows).

### Our first PP4 + DPA4 on our own stack (same nodes, before reproducing the kit; C80)

| run | change | score | TTFT mean / p90 s | TPOT ms | status |
|---|---|---|---|---|---|
| ppdc4 | PP4 prefill + DCP4 decode | 31,076 | - / 21.28 | 23.5 | reference (DCP4) |
| ppda1 | decode leg switched to DPA4 (mem 0.95, max-running 96, graph 64) | 34,288 (+10.3 %) | 9.10 / 22.95 | 20.0 | kept (DPA4 beats DCP4) |
| ppda3 | ppda1 + router R2 (`--decode-input-demand`) | 36,543 (+6.6 %) | - / 10.04 | - | kept |
| ppda2 | ppda1 + KF decode kernel overlay | 40,780 (+18.9 %) | - / 18.25 | 14.2 | kept |

Gap ppda1 vs the teammate's 37,310: TPOT, prefill queue/forward and KV transfer were equal; the extra TTFT sat in
decode pre-allocation wait per DP rank (3.69 / 7.45 / 5.20 / 3.60 s vs 1.19 / 0.96 / 1.65 / 1.22 s); each of our 4 decode
ranks received exactly 2,379 requests (count split) while one KV-full rank queued. Router R2 closed most of it.
(Mechanism for the count split: INFERRED from the per-rank counts.) Before this, the PP4 prefill itself came from a
directive to fix prefill load imbalance with PP rather than router tuning: PP4 prefill + DCP4 decode swept C56 27,426 /
C64 29,817 / C72 31,128 / C80 31,076 (ppdc2/ppdc4, vs 25,197 for the DCP4 decode with a TP4/DPA prefill at C56). Why
DPA4 and not DCP4 on the decode leg: `decode-dpa-vs-dcp`.

### Reproduce, then stack one variable at a time (our nodes, 10-23..10-28)

Run ids: `llrN` = the N-th run of this reproduction campaign; `llr37` = the best-stack configuration at C104.

| run | change (one variable vs reference) | reference | score | delta | conc | date | status |
|---|---|---|---|---|---|---|---|
| llr1 | teammate kit reproduced (same kit + image recipe, our nodes) | teammate 37,310 | 37,392 | +0.2 % | C80 | 10-23 | base |
| llr2 | decode mem 0.92 -> 0.95 | llr1 | 35,997 | -3.7 % | C80 | 10-23 | neutral (qps +2.4 %, TTFT p90 -36 %, mean ISL -6 %) |
| llr3 | `index_share_for_mtp_iteration=true` both legs | llr1 | 37,743 | +0.9 % (TPOT -3.4 %) | C80 | 10-23 | kept |
| llr4 | decode detokenizer workers 4 | llr3 | 37,601 | -0.4 % | C80 | 10-23 | neutral, not kept (inside the C80 band; TTFT p90 +9 %) |
| llr5 | KF decode kernel overlay (sparse MLA, indexer, MoE) | llr3 | 40,777 | +8.0 % (step p50 70.1 -> 55.3 ms) | C80 | 10-24 | kept |
| llr6 | decode custom all-reduce on | llr5 | 40,937 | +0.4 % (TPOT -4.8 %) | C80 | 10-24 | kept (garble source, see Watch out) |
| llr7 | decode `SGLANG_OPT_USE_TOPK_V2=false` (KF top-k engages) | llr6 | 41,679 | +1.8 % | C80 | 10-24 | kept |
| llr8 | decode mem 0.95 (with KF + custom AR, K5) | llr7 | - | - | C80 | 10-24 | void (HSA out of resources) |
| llr9c | decode graph capture list of 11 sizes | llr7 | 37,990 | -8.9 % | C80 | 10-24 | rejected (padding, step +19 %) |
| llr10 | decode mem 0.93 | llr7 | 41,453 | -0.5 % | C80 | 10-24 | neutral, kept as base; later not robust |
| llr11 | prefill `--pp-async-batch-depth 1` | llr10 | 42,506 | +2.5 % | C80 | 10-24 | kept |
| llr12 | decode radix cache + router session affinity both | llr11 | 40,814 | -4.0 % | C80 | 10-24 | rejected (DP-rank imbalance) |
| llr13 | decode `--stream-interval 30` | llr11 | 42,892 | +0.9 % | C80 | 10-24 | neutral, kept |
| llr14 | decode `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8` | llr13 | 43,043 (3-run mean 42,689) | +0.35 % | C80 | 10-24 | neutral, kept |
| llr15 | `--pp-async-batch-depth 2` | llr14 | 42,411 | -1.5 % | C80 | 10-24 | rejected |
| llr17b | prefill chunk 8192 -> 4096 (decode mem 0.92) | llr14 | 42,225 | -1.9 % | C80 | 10-25 | rejected |
| llr21 (x3) | prefill `SGLANG_PP_COMM_OVERLAP=1` | llr14 config mean 42,689 | mean 43,399 | +1.7 % (TTFT p90 9-10 -> 6.6-7.2 s) | C80 | 10-25 | kept (garble source) |
| llr23 | concurrency 80 -> 88 | llr21 mean | 44,233 | +1.9 % | C88 | 10-25 | kept |
| llr24 | concurrency 96 | llr23 | 44,432 | +0.45 % | C96 | 10-26 | kept (base) |
| llr26 | MTP draft MoE online FP8 (K5) | llr24 | 45,066 | +1.4 % | C96 | 10-26 | kept |
| llr27 | MTP K3 (EAGLE 3/1/4, sim 2.99) | llr24 | 46,565 | +4.8 % (step p50 55.3 -> 44.6 ms) | C96 | 10-26 | kept (rests on simulated acceptance) |
| llr29 | K3 + draft FP8 | llr27 | 47,014 | +1.0 % | C96 | 10-26 | kept |
| llr32 | aiter BF16 GEMM tuned csv #1 (75 shapes) | llr29 | 47,447 | +0.9 % | C96 | 10-26 | kept |
| llr33 | decode mem 0.93 -> 0.95 | llr32 | 47,957 | +1.1 % (KV +4.2 %) | C96 | 10-26 | kept |
| llr35 / llr35r | aiter GEMM csv #2 (49 FP8-draft shapes) | llr33 | 47,843 / 47,950 (mean 47,897) | -0.2 % | C96 | 10-27 | neutral, kept |
| **llr37 / r / r2** | **concurrency 96 -> 104** | llr35 mean 47,897 | **48,713 / 48,103 / 47,795, mean 48,204** | +1.7 % (single) / +0.6 % (mean) | C104 | 10-27..28 | **kept, best stack** |
| llr39 | concurrency 112 | llr37 | 45,668 | -6.3 % | C112 | 10-27 | rejected |
| llr43 | concurrency 108 | C104 mean 48,408 | 47,322 | -2.2 % | C108 | 10-27 | rejected |
| llr51 | decode mem 0.95 -> 0.96 | C104 mean 48,204 | 48,806 | +1.2 % (qps flat, ISL +1.5 %) | C104 | 10-28 | open (not replicated) |

Net: kit reproduction 37,392 -> best-stack mean 48,204 = +28.9 % (computed from the two numbers); best single run
48,713 vs the teammate's 37,310 = +30.6 % (computed). Largest single steps: KF decode kernels (+8.0 %), MTP K3
(+4.8 %), pp-async depth 1 (+2.5 %). Neutral / rejected items on this shape (dp-lm-head -3.1 %, local control broadcast
-0.8 %, KF fused indexer -1.5 %, INT4 quick reduce -0.4 %, DP-controller blocking poll -1.7 %, MLA bmm configs +0.9 %,
graph cap 80 -0.3 %, draft MXFP4 -0.3 %, mem 0.96 at C96 +0.04 %, chunk 16384 -2.2 %, HiCache io `page_first_direct`
prefill 0.21 batch/s, stopped) are in `case-rejected-ledger`. "C104 mean 48,408" in some rows = mean of llr37 / llr37r
before the third replicate (llr37r2 47,795) brought it to 48,204.

### llr37 accounting (the reference point)

48,713.28739 total tok/s/GPU = 48,310.33559 input (replayed, cache hits included) + 402.95180 output; 11,627 records,
1,155 warm-up dropped, 5 errors; qps 3.20894; TTFT p50/p90 5.97246 / 14.97585 s; mean TPOT 15.03 ms.

### Leg state per operating point (where the limit sits)

| point | stack | decode KV usage mean | decode prealloc-wait (frac of time) | decode step p50 ms | decode running (4 ranks) | prefill PP0 batch/s | TTFT p50 / p90 s |
|---|---|---|---|---|---|---|---|
| C80 llr21r | PP comm overlap stack | 0.75 | 0.11 | 52.5 | 46.4 | 2.25 | 2.99 / 6.62 |
| C88 llr23 | same | 0.85 | 0.35 | 53.3 | 49.1 | 2.07 | 4.09 / 11.96 |
| C96 llr24 | same | 0.90 | 0.59 | 55.3 | 51.7 | 1.96 | 5.51 / 16.27 |
| C96 llr35r | K3 + FP8 draft + GEMM csvs + mem 0.95 | 0.86 | 0.35 | 42.3 | 12 per rank (mean) | 1.93 | 5.0 / 13 |
| C104 llr37 | best stack | 0.92 | 0.58 | 42.4 | - | 1.93 | 6.0 / 15.0 |
| C112 llr39 | best stack | 0.95 | 0.90 | - | - | - | 10.0 / 23.4 |

At C96 (llr24) the decode GPUs were 100 % busy (min 98) with VRAM 286-288 of 288 GiB; the prefill GPUs were 61-81 % busy.
Raising concurrency 80 -> 96 (+20 %) gave +2.3 % req/s; the extra requests waited for decode KV. Within a run decode
running fell from ~66 to ~36 while KV usage stayed 0.92-0.94 because later AgentX turns are longer (mean ISL ~100k in the
first 30 min vs 147-169k in the last 20 min). Classification "decode-bound at C96+" rests on these probes; whether KV
capacity limits throughput or only accompanies it is INFERENCE.

### Correctness-constrained envelope (same shape, simulated acceptance, correctness itself not confirmed)

| run | settings | conc | score | transfer timeouts (1800 s) |
|---|---|---|---|---|
| llr44 | best stack minus PP comm overlap | C104 | 41,457 (-14.4 % vs 48,408) | 12 |
| llr45 / llr45r | minus overlap and decode custom AR | C104 | 42,186 / 37,919 | 14 / 17 |
| llr46 | same | C96 | 42,543 | 5 |
| **llr48** | same | C88 | **44,245** | 1 |
| llr47 | same | C112 | 39,475 | 21 |
| llr37 / llr37r | best stack (both on) | C104 | 48,713 / 48,103 | 3 / 4 |

The overlap-off / custom-AR-off settings (correctness not verified) were prefill-bound (prefill PP0 1.5-1.7 batches/s vs 1.93 with overlap on); the timeouts rise with
concurrency and with overlap off (correlation only; prefill-side cause not measured).

Second-hand (teammate, 10-27/28, other node pair): the bisect found that `SGLANG_PP_COMM_OVERLAP=1` and
`--pp-async-batch-depth 1` each break prompts longer than one chunk (a non-final chunk's KV is RDMA-read before the stage
compute finishes); a PP chunk-wait patch (v3, an event on the forward stream before middle-chunk sends) fixed it: the full
llr35 stack + v3 gave 1319-probe score 0.972 with 0 garbled, needle 16k 64/64, 100k 16/16, and C104 performance 48,360
(one teammate run on another node pair vs our 48,408 without v3; v3 cost not isolated). On that v3 stack the teammate then measured prefill HiCache knobs at C104 (single runs unless noted):
eviction headroom 512K tokens (E1) 49,807 / replicate 49,631 (+3.0 / +2.6 %), HiCache 500 GB 49,909 (+3.2 %, exceeds the
InferenceX DRAM budget), both 50,574 (+4.6 %), HiCache 300 GB + E1 49,583 (+2.5 %). See `pp-comm-overlap` and
`best-stack-garble`.

## Environment

- Two nodes, 8 x MI355X (gfx950, 288 GiB) each; the shape uses one single-NUMA quad per node (GPU4-7 on both in the
  campaign), <prefill-node> -> <decode-node> cross-node; 8 RDMA NIC rails per node, 400 Gb/s each, rails isolated
  (rail i reaches only rail i), RoCEv2 GID index 1, dma-buf registration enabled.
- Host RAM: ~1 TB pinned for prefill HiCache (250 GB x 4 PP ranks) plus model and runtime.
- `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches, built from Infera commit fdbafb60
  `deploy/docker/Dockerfile.sglang` on base `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018`; reported SGLang
  version 0.5.22.dev20261018+g8dee3f6bdb; ROCm 7.2; Mooncake faae8dd4 + two RDMA diffs (destination-local rail, RC ACK
  timeout); infera Rust router; etcd v3.5.14.
- Runtime additions: prefill `deepseek_v2.py` PP fix (config.hidden_size instead of embed_tokens on non-first stages),
  decode kernel overlay mounted read-only, two aiter BF16 tuned-GEMM csvs mounted into aiter's `model_configs`.
- Model: GLM-5.2-MXFP4 (public HF `amd/GLM-5.2-MXFP4`), FP8 E4M3 KV, DSA attention, NextN MTP.
- Benchmark: InferenceX 918524ff AgentX (`semianalysisai/cc-traces-weka-062126`), HTTP session ids from correlation
  ids. Details: `items/env/environment.md`.

## Watch out

- **Simulated acceptance is not correctness.** Every score above forces MTP acceptance (3.61 / 2.99). Real acceptance
  on a tuning node was 2.81 (K5) / 2.61 (K3) on AgentX-style synthetic prompts and 3.92 / 3.24 on real coding prompts;
  the K3-over-K5 gain rests on the simulated values.
- **The 48.2k stack is not output-correct.** With real acceptance it garbled (teammate bisect: prefill
  `SGLANG_PP_COMM_OVERLAP=1` mainly, and `--pp-async-batch-depth 1` on long prompts; decode custom all-reduce adds
  short-prompt garbling; on a tuning node the kit decode flags `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion`
  with custom AR also gave garbage, flag not isolated). Earlier the teammate had found decode custom AR correct on a 4+8
  TP8/DPA decode (GSM8K 0.9659/0.9674, 200-probe 0 garbled) and +0.2 % on 4+4 C80 (37,400 vs 37,310), second-hand; the
  kit README itself says to keep `--disable-custom-all-reduce`. Removing overlap and custom AR cost -8.6 to -21.7 % (vs 48,408) and made
  runs unstable (37.9-42.2k at C104) with more 1800-s KV transfer timeouts; the peak moved down to C88. A teammate patch
  (v3, second-hand) restored correctness with overlap and async on (see Result).
- **Kit argument traps.** The worker passes `--chunked-prefill-size 32768` early and the PP override later (last wins);
  the PP chunk default is 16384 unless set (8192 is best here; 16384 -2.2 %). Extra args are appended, so a later
  `--json-model-override-args` or `--mem-fraction-static` overrides the kit's value: check `server_args` in the log.
  The AgentX JSON reports prefill TP4 / DPA although the worker runs PP4 x TP1; the 8-GPU denominator is still right.
- **Prefill must carry the decode's EAGLE flags** or the decode's draft layer reads uninitialised KV (and its top-k runs
  15-170x slower); costs one more layer on the prefill (~4.6 GB per GPU). Source: the teammate kit README (measured on a
  v0.5.21 image, second-hand).
- **Non-first PP stages crash** on `embed_tokens.embedding_dim` in this SGLang version; mount the fixed model file.
- **Router**: with count-based decode picks one decode DP rank fills its KV while others have room (gap -8 % vs the
  reference; count-split mechanism INFERRED); R2 (`--decode-input-demand on`) recovered +6.6 % (ppda3). Router DP-rank
  affinity: see How to run (set off by reasoning, not measured). Decode radix cache with session affinity "both" pinned
  sessions to hot ranks (-4 %).
- **Decode memory headroom is regime-dependent.** 0.93 survived five runs then aborted (HSA out of resources) when one
  rank admitted more; 0.95 aborted at K5 with KF + custom AR (llr8) but ran at K3 + draft FP8 (llr33), where the graph
  memory was 10.5 -> 7.5 GB (whether that is why it ran is not established). A per-rank graph cap of 80 likewise crashed
  at K5 (llr25) and ran at K3 (llr31). Re-test the memory fraction after any change that alters graph or kernel memory.
- **Coarse CUDA-graph capture lists cost step time** (-8.9 %): batches pad up to the next captured size; the 11-size list
  freed only ~0.9 GB.
- **Closed loop moves the queue.** A faster decode (llr3 -> llr7: step 70.1 -> 50.5 ms) lowered running per rank and grew
  prefill pending tokens 148k -> 367k; scores still rose. Do not read a growing upstream queue as a regression.
- **Mix drift.** Mean ISL varies by up to 6 % between runs (llr2) and within a run (100k -> 147-169k); report ISL with
  every score.
- **Profiling perturbs**: the profiled replicate llr7r scored 38,935 vs 41,679 (prefill trace save stalled each stage).
- **Many inherited kit knobs were never isolated** on this shape (SPF, write_back, HiCache size on our nodes, tokenizer
  workers 4, layer partition); they came with the reference recipe.
- Open at machine release (10-28): llr51 (mem 0.96) replicate, prefill mem 0.91 (llr53, stopped at start), bucketed
  prefill GEMM retune (3,523 untuned shapes), verify-graph trace, HiCache load timing per PP stage; a decode
  `empty_cache` guard patch was ported to the kit image but never run on this shape.

## Open directions

- **Not tried or not isolated on this shape** (GLM-5.2 numbers are priors, not rules): P:D > 1 (2P(PP4)+1D was measured by a teammate only before the
  prefill-EAGLE-flags change) and a DEP decode (`shape-pd-ratio-instances`); the inherited kit knobs (SPF, write_back,
  HiCache 250 GB, layer split; the tree records a teammate 19/19/20/20 split at -1 %); prefill mem 0.91 (llr53, not run);
  llr51 mem 0.96 replicate; bucketed prefill GEMM retune (3,523 untuned shapes; a teammate measured < 1 ms/stage/step for
  the main TP1 shapes); the decode `empty_cache` guard; the verify-graph interior (0 kernel records); HiCache L2 load
  timing per PP stage (`async-cpu-tier`); HiCache E2 (no write fence) and ring decoupling E4 (`pp-lockstep-bubbles`).
- **When the conclusion could flip (INFERENCE):** if decode KV per request is small (shorter ISL, smaller KV per token)
  the decode stops being KV-bound and the single prefill instance may bind first (the teammate saw one prefill enough
  only up to ~C88), favouring 2P1D; with low prefix reuse the prefill does more new work and 1:1 is unlikely to hold;
  without MTP, decode radix becomes available (`context-resend-decode-radix`, `spec-cache-interactions`); a DCP decode
  with sharded index-K (ATOM reference: PP4 + TP4/DCP4, 48.2K input tok/s/GPU at C112, second-hand) could change the
  DPA-vs-DCP verdict (`decode-dpa-vs-dcp`, `dcp-upstream-landscape`).
- **If this lever stalls:** move to `shape-pd-ratio-instances` (P:D ratio, DEP decode; GB300 Dynamo 3xPP4 + DEP8, 12:8,
  second-hand), `decode-dpa-vs-dcp`, `context-resend-decode-radix` (decode prefix reuse with a router that trades hit
  vs load; radix + affinity "both" cut transfer MB p50 864 -> 45 but cost -4 %), `async-cpu-tier`, `hicache-evict-headroom`.
- **Cheap analysis before a GPU run:** read `scheduler_pp_mixin.py` (PP consensus release at :341-342 / :611-634 /
  :659-679, `_pp_wait_forward_dependencies`), the HiCache `start_writing` / `evict_to_free_tokens` path, the decode
  admission in `decode.py` (`process_decode_queue`) and `data_parallel_controller.py:906` with LSP/serena; search
  upstream issues/PRs on PP prefill + PD, EAGLE with decode radix / multi-turn reuse, and DSA DCP on ROCm (GLM-5.2
  examples: Infera PR #209 (ATOM recipe analysis; MLA bmm configs), sglang PR #44322 ROCm triton DCP (merged
  2026-10-28), sglang #42618 sharded index-K (closed unmerged 2026-10-27), sglang #42553 GTT HiCache). Read the
  per-stage TTFT split per decode DP rank, decode KV usage / prealloc-wait fraction, prefill per-stage busy and
  inter-step gaps, and whether KV transfer latency scales with size. Decisive / unnecessary: if transfer latency does
  not scale with size (r <= 0.2 here), more bandwidth is unnecessary; if the prefill queue is mostly empty and decode
  KV sits >= 0.9, a P:D > 1 run is unlikely to help (INFERENCE) and decode capacity is the lever; if the prefill queues
  while the decode KV has room, a 2P1D run is the decisive experiment.

## Mechanism (evidenced)

- Decode step anatomy at llr7 (torch trace, 40 steps x 4 ranks): step p50 50.93 ms, verify graph ends <= 42.3 ms after
  launch, draft 4.12 ms, draft_extend 2.21 ms, idle ~0.86 ms; GPUs 99-100 % busy. Interior of the verify graph not
  recorded (0 kernel records). The profiled run itself was perturbed (see Watch out).
- Prefill PP stages 71-76 % busy (llr7) with 88-101 ms inter-step gaps; the real PP p2p transfer is ~3.8 ms per batch per
  link; the gaps are a serial CPU handshake (INFERENCE from the trace ordering). Later trace (llr37 + v3, teammate, second-hand):
  52-54 % busy, HiCache write_back eviction waiting on the running forward.
- The ~1.5 s KV transfer latency at C80 does not depend on size (r <= 0.2) and is ~4 PP0 iterations; INFERENCE: release
  waits for the PP consensus round. RDMA on the prefill node averaged 16.35 GB/s = 8.2 % of line rate (p90 33.45 GB/s), 0 retransmits
  (one ~2-min window inside the profiled llr7r replicate, scored 38,935):
  more bandwidth is not indicated for this shape (p90 against the 200 GB/s line rate of the 4 active rails).
- Decode KV at C80 (llr7): ~3.0 M tokens per rank, ~180k tokens per running request, usage >= 0.95 in 23-28 % of the
  time; 40-52 % of pre-allocation wait time falls at usage < 0.95, so capacity does not explain all admission waits.

## Sources

- Pack-up llrepro-pp4-dpa4 (2026-10-24): README results, notes 1-6, kit README (recipe, notes 4-10, reference numbers),
  kit worker.sh, image record.
- Pack-ups llrepro-kf-ar-topk (10-24), llrepro-atomdyn-tune (10-25, incl. llr7r trace report, gap audit),
  llrepro-ppcomm-c88 (10-25), llrepro-c96-bottleneck (10-26), llrepro-k3-mtp (10-26), llrepro-k3-fp8-gemm-mem (10-27),
  llrepro-c104-conc (10-27), llrepro-garblefree-sweep (10-28), llrepro-c104-tail (10-28, OPT_LEDGER sections A, F,
  site file llr37r2, worker.sh).
- Pack-up ppda-pp4-dpa4-kf (10-23): README, gap-vs-reference analysis.
- Patch inventory 10-27: PUBLIC_REPRODUCE sections 1-4 (frozen software, operating point, accounting).
- Teammate notes (second-hand): 2P1D v0.5.22 campaign README, 4+4 C64/C80 sections (10-22); kit README reference
  numbers and notes 6 and 10; prefill custom-AR notes (10-23); prefill-opt 10-27/28 (PP chunk-KV race, v3 patch, trace,
  HiCache eviction-headroom / size runs).
- Weekly report 10-19..10-26.
