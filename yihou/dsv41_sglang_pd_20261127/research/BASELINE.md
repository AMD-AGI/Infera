# BASELINE: SGLang PD vs llying's vLLM PD for DeepSeek-V4.1-Flash on MI355X (AgentX), synthesis 2026-11-27

Synthesizer output over seven lens reports (all in this directory): `llying_latest.md` (L), `run_data_timesplit.md` (RD),
`sglang_pd_code.md` (SC), `vllm_pd_code.md` (VC), `model_structure_impl.md` (MS), `kb_prior_work.md` (KB),
`ix_sglang_dsv41.md` (IX), `public_material.md` (PM). Where this file states a number, the lens file holds the
pointer to the raw file / code line; the lens is named in brackets.
Tags: **[FH]** first-hand (code, data file, log, official page; read by a lens or by me, pointer given);
**[2H]** second-hand, arithmetic or inference. Nothing here was run on a GPU.
Items I read myself for this synthesis (beyond the lens files) are marked "(synth read)".

---

## 1. Pinned vLLM reference

| | value | config | evidence |
|---|---|---|---|
| **Target (llying best)** | **503,150 tok/s/GPU** | R14: 1P1D on 4 GPUs (P vLLM DP2xTP1 GPUs 0,1, MoE TP over 2 ranks, a4w4 prefill MoE, 16,384-token eager steps; D DP2xTP1 GPUs 2,3, FULL decode graphs to 1728 tokens, prefill-schedule-interval 2), c704, Mooncake ionic_2, UMBP host tier 428 GB (HIP VMM, NUMA interleave), Engram cpu_offload (HIP VMM), Infera Rust router kv-aware + session affinity (listen backlog 4096), DSpark K=5 synthetic AL 3.51, fp8_e4m3 KV, GMU 0.95; crusoe v3-006, 2026-11-25 18:06Z, 3629.9 s | [FH L §1-2: `LY/raw/pd1p1d-c704-r4-hipvmm-1125T1617/summary.txt`; aiperf json 7,305,627,873 tok / 3629.946 s / 4 = 503,151] |
| same config, other nodes | 486,815 (v3-162), 491,465 (v3-233); llying's mean ~493,800, spread ~3.3% | | [FH L §1, `LY/EXPERIMENT.zh-CN.md` R17] |
| our repro (R5 config, c640) | 489,954 | same path minus R14 stability fixes | [FH crusoe `llying_repro/w/logs/summary.log:14`] |
| newer than R14 | none in git as of `fb00ff0e0` (11-26 10:31Z); R19 (shared-expert overlap) result not pushed | | [FH L §1; open] |

llying states the R10b->R14 changes (Engram/UMBP/UVA in HIP VMM, THP off, backlog) are stability fixes, not perf levers
[FH L §2]. **Use 503,150 as the number to reach and ~493,800 as the same-config mean.** Our SGLang must be compared on the
same window (3600 s) for a claim; FAST-1200 is screening only (KB: 1800 s reads ~6% lower than 3600 s on GLM [FH KB §2]).

Context numbers, not targets: SGLang colocated #5034 TP4 DPA4 EP4 c256 249,096 (CI) / 250,044 (our crusoe repro) [FH IX §2,
RD §1]; vLLM colocated DEP8 c1024 515,633 (unpublished CI, #5195, rejected for merge 11-25) [FH IX §0.3]; AMD SGLang PRs
#52769/#52770 report ~400k "tok/s" colocated DEP2 c256 + HiCache, metric scope and window unstated [FH body; 2H as a
per-GPU number, PM §0.2]; no SGLang DSv4.1 PD entry on MI355X exists in InferenceX or any IX PR [FH IX §0.1, PM §0.1].

---

## 2. Side-by-side baseline per stage

Runs: **V** = vLLM PD R14 c704 (503,150) and our R5 repro c640 (489,954) on crusoe; **S** = our SGLang PD-A s3a10/s3a10f,
P TP4 DPA4 EP4 GPUs 0-3 + D TP4 DPA4 EP4 GPUs 4-7, MoRI ionic_0..3, c256, FAST 1200 s, **openai** node (not crusoe),
136,868 over 8 GPUs, 3.25% errors (357) [FH RD §0-1].

| stage | quantity | vLLM PD (V) | SGLang PD-A (S) | tag / source |
|---|---|---|---|---|
| score | tok/s/GPU | 503,150 (R14) / 489,954 (repro) | 136,868 (8 GPUs, 1200 s) | [FH L, RD §1] |
| score | qps per GPU (input = 99.2% of score) | 3.86 (repro) | 1.07 | [FH RD §1; 2H division] |
| topology | P : D GPUs | 2 : 2 | 4 : 4 | [FH] |
| topology | P parallel | DP2 x TP1, MoE TP over 2 ranks (AG+RS) | TP4 DPA4 EP4, a2a `none` | [FH VC §1, SC §4] |
| load | concurrency / sessions per GPU | 704 / 176 (R14); 640 / 160 (repro) | 256 / 32 | [FH] |
| load | effective in flight (aiperf) | 491 of 640 (77%) | 112 of 256 (44%) | [FH RD §1] |
| router | P pick | Infera Rust: per-DP-rank exact prefix from engine KV events, `-20*hits + active + recent`, session affinity (X-Session-ID, TTL 3600 s) | sgl-model-gateway `cache_aware` (approx. char tree, min-load fallback), `--dp-aware`, no session key | [FH VC §0.5, §1.1] |
| router | D pick | D is one worker; vLLM DP client picks rank by live load + KV-pressure | router round-robin pins `data_parallel_rank`; load- and KV-blind | [FH VC §0.4, G6] |
| router | leg dispatch | serial: D leg posted after P reply | concurrent P and D legs; D preallocates on arrival; P computes only after D prealloc (`optimistic_prefill_attempts=0`) | [FH VC §0.3, SC §1.2] |
| prefill | uncached tok/s per P GPU (window avg) | 42.8k (R14); 38.9-40.0k (repro) | 10.4-13.6k (profiling window); steady minutes 12.5-16.9k | [FH L §3, RD §2b, §6a] |
| prefill | step / batch cadence at 16,384-token chunks | 346 ms p50 full-chunk step (repro); 332 ms mean (R14) | ~0.92 s gap between back-to-back batches per DP rank (= ~17.5k tok/s per rank) | [FH RD §2a/2b; definitions not identical] |
| prefill | busy | step time 92% of wall (steplog) | scheduler non-idle 97% (CPU-side counter); GPU busy not measured | [FH RD §2a, §6b] |
| prefill | waiting queue per rank | 27-29 avg (repro), p90 ~75; ~70 (R14) | `#queue-req` 0.6-3.0 avg | [FH RD §2a/2b, L §3] |
| prefill | decoder SWA bounded replay (layers 21-39 on last 128 tokens) | **ON** (startup log, model.py:744) | **OFF** (auto-resolved False for PD on ROCm, deepseek_v4_hook.py:503-519) | [FH MS §0.1, VC §0.1] |
| prefill | routed MoE quant | a4w4 (`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`) | A8W4 (MXFP8 act x FP4 w); no DSv4.1 a4w4 switch found | [FH MS §0.6, VC G2] |
| prefill | P GPU time split | R14 rank 0 5.38 s profile: comm 42%, routed MoE ~830 ms, sparse MLA 256 ms, shared expert ~250 ms | **none exists** | [FH L §3; MS open Q2] |
| prefill | prefix hit (server) | 0.980 = GPU 0.412 + UMBP 0.568 (repro); R14 0.979 | 0.957 batch-level (GPU radix only, no host tier) | [FH RD §2a, §6a] |
| prefill | uncached tokens vs trace theory | +19% | +29% | [2H RD §4] |
| prefill | host KV tier | UMBP 428-449 GB | none (HiCache off) | [FH VC G10] |
| transfer | backend | Mooncake, 1 NIC ionic_2, 10 sender threads, whole request after P finishes, SWA clipped to 5x32 blocks | MoRI, ionic_0..3, per chunk after each forward, 8 shard threads each blocking on completion | [FH VC §1.3, SC §1.3] |
| transfer | bytes per request | 423 MB per xfer mean (25,016 xfers for 56,038 req) | 220 MB mean (225 MiB per request) | [FH RD §6e, SC §3] |
| transfer | time | `mooncake_xfer_time` 27 ms mean (transport op) | `prefill_transfer_kv_cache` 0.78-0.80 s mean (queue entry -> retire; not the same measurement) | [FH RD §6e] |
| transfer | failures | 0 | 351-376 "Work Request Flushed Error", all on DP1, continuous from 01:33:24 (second half of window) | [FH RD §2b, SC §3] |
| transfer | decode prefix reuse | none (D `--no-enable-prefix-caching`) | none (D radix off) -> full prompt KV every turn | [FH MS §0.4] |
| decode | running per D rank | 204 avg, p90 263 (R14) | 15.6-19.5 avg (steady 19-25); cap 64/rank | [FH L §3, RD §6a] |
| decode | step model | 21.1 ms + 0.335 ms x reqs (R14); 99 ms p50 at reqs p50 219 | ~29.5 ms at ~20 reqs (estimate from gen tok/s) | [FH L §3, RD §2b; S is 2H formula] |
| decode | output tok/s per D GPU | ~7,582 (R14) | 2,053 | [2H divisions L §3, RD §1] |
| decode | KV usage | 0.58 avg (pool 40.7M tok/rank) | 0.17-0.18 (pool 27.7M tok/rank) | [FH] |
| decode | capacity config | max_num_seqs unset (1024/rank), graphs to 288 req | MR 256 -> 64/rank, graph bs 64, `swa-prefix-tails 12288` on D (~110 GiB/rank of SWA tails unusable with radix off) | [FH VC G7, MS §0.2] |
| spec decode | | DSpark K=5, synthetic 3.51 (D), block on P | DSpark block 5, simulated 3.51 both roles; accept len 3.50-3.51 | [FH] |
| KV layout | bytes per global token | fp8_e4m3 plain rows, ~1450 B | V4 record 1632.5 B (V41 = 890 B available, decode fast path V4-gated) | [2H arithmetic MS §0.3, FH code] |
| kernels | | aiter Triton sparse MLA, mxfp4 indexer, kf-optimised mHC, Rust frontend | aiter_sparse / swapab, OPUS sparse prefill, FlyDSL FP4 indexer; Python frontend, 2 tokenizer workers | [FH MS §1.2; kernel-level parity not compared] |

---

## 3. Where the gap comes from (only as far as the evidence goes)

Score arithmetic [2H on FH numbers, RD §1/§4]: input tokens are 99.2% of the score, so tok/s/GPU = qps x ISL / GPUs.
vLLM 3.86 qps/GPU vs PD-A 1.07 = 3.6x at similar ISL (126k vs 127k). This splits into:

**3a. Per-P-GPU prefill rate: the largest measured difference.** vLLM computes 38.9-42.8k uncached tok/s per P GPU; PD-A
10.4-13.6k window average, ~17.5k back-to-back per DP rank [FH]. At equal 16k chunks the batch cadence is 346 ms vs ~0.92 s
(~2.7x) [FH data, 2H ratio; cadence definitions differ]. Ceiling [2H RD §4]: at 17.5k tok/s and ~5.6k uncached tokens per
request one SGLang P GPU sustains <= ~3.1 req/s; at P:D 1:1 that is <= ~200k tok/s/GPU even if D and transfer keep up.
Reaching ~490k at 1:1 needs ~7.7 req/s per P GPU, i.e. ~43k uncached tok/s per P GPU at today's uncached tokens per request
[2H]. **No P:D ratio alone closes this**: even with unlimited D, 3.1 req/s per P GPU x 127k ISL is ~394k input tok/s per P
GPU, which must be divided over P + D GPUs [2H].
What makes the SGLang P batch 2.7x longer is **not measured** (no SGLang P trace exists). Differences on record
(each is a code/log fact, effect unmeasured on SGLang): bounded replay ON vs OFF (DeepSeek: "nearly halving total prefill
computation" [FH PM §2.1, DeepInfer line 241]; MS estimates ~7.9B vs ~16B active params per uncached token [2H]); a4w4 vs
A8W4 MoE (llying's own progression 463,531 -> 486,737 with a4w4 as the R5 lever [FH L §1]); TP4 DPA4 EP4 (DP-attention sync,
all 4 ranks show the same 0.92 s gap [FH RD §4]) vs DP2xTP1 MoE-TP; P scheduler loop 67-70% in `process_batch_result`
(blocking `copy_done.synchronize()`), at most 2 forwards in flight [FH SC §1.2, RD §6b].
-> **Open, settles with:** a torch/rocprof trace of one P batch on PD-A (attention / MoE / indexer / comm / idle) plus a
P-only A/B with bounded replay on.

**3b. Load: PD-A at c256 is not saturated.** No queue is deep (P `#queue-req` 0.6-3.0, P `#inflight-req` 3.4-4.4,
D `#prealloc-req` 0, D running 15-19 of 64); only 112 of 256 lanes in flight [FH RD §3]. Steady-minute P throughput is
72-97% (mean 88%) of its back-to-back rate [2H RD §2b]. vLLM runs with P waiting 27-70/rank, i.e. P always has work.
So part of PD-A's P under-rate is under-load. The "P-bound" reading is consistent with P utilisation but not with the
queue counters [FH RD §3].
-> **Open, settles with:** a concurrency step on the same servers (c256 -> c512): P-bound shows P `#queue-req` growing and
D running flat; load-limited shows both P and D throughput rising. Also: why 56% of lanes are idle (per-lane timelines in
`profile_export.jsonl`).

**3c. GPU count / P:D.** PD-A spends 4 GPUs on a decode stage that runs 15-25 requests/rank at ~30% of its row cap and 0.17
KV usage [FH]. vLLM's D runs ~204/rank. Per Little's law the D batch follows from arrival rate (low because of 3a/3b) [2H];
D capacity is not shown to be a limit in either stack. A P-heavier split on 8 GPUs is blocked today: P6D2 failed because
**PD decode at TP2 dies at the first request** (Triton HIP 209 in `dspark_accept.py:563`, 6 reproductions) [FH
`dsv41_vllm_pd_20261119/resume.e2e.md` (synth read)]. PM records an open ROCm bug with the same signature on PD decode ranks
(KFD double-counting of NIC-pinned VRAM; "DeepSeek-V4.1-Flash hit this at any usual fraction"; #51758/#50938) [FH PM §5.1];
whether that is our P6D2 cause is **open** [2H link]. Settles with: amdgpu driver version on the node and a TP2 decode bring-up
at lower mem-fraction (or with #51758's custom pool).

**3d. KV transfer.** PD-A moves 220 MB/request (whole prompt each turn; decode has no prefix cache, same as vLLM) [FH];
the transfer stage is 0.78 s mean but its queue state is shallow, so it is not shown to be the bound [FH RD §3]. It did
carry the run's only failure: P/D DP1 "Work Request Flushed Error" for the second half of the profiling window; the 136,868
includes ~10 min with one of four DP pairs failing [FH RD §2b]. Lost score from that is **not measured** (settles with a clean
replicate). MoRI shard key `room % shards` (KB/#42163 DP-residue trap) and shard-serial completion are code facts with no
measured effect on PD-A [FH SC §1.3, KB §3.3]. A Little's-law mismatch (P inflight 3.8/rank implies ~1.8 s residence vs 0.78 s
measured stage) is unexplained [FH RD §3, open].

**3e. Cache hit.** vLLM computes 19% more than trace theory, SGLang 29% more [2H RD §4]; uncached tokens per request are
~5.0k (vLLM) vs ~5.6k (SGLang profiling window) [2H]. This is a ~10% effect, not the 2-3.6x [2H]. vLLM gets 0.568 of its
hits from the UMBP host tier and routes by exact per-rank prefix with session affinity [FH]; SGLang PD-A has neither.

**3f. Decode step and kernels.** At ~20 requests the per-step decode times are close (vLLM model 26.8 ms, SGLang ~29.5 ms)
[2H RD §4]; decode per-step speed is not shown to matter at current load. Kernel parity is not compared anywhere.

**3g. Cross-cluster caveat.** PD-A ran on an openai node; the vLLM numbers are crusoe. Colocated SGLang differs by 1.9%
between the two clusters (245,355 vs 250,044) [FH RD §1]. Our first crusoe PD point is already queued (section 5).

---

## 4. Ranked levers for SGLang PD

Ranking = (size of the gap it addresses, from section 3) x (strength of evidence) / cost. Expected effects are hypotheses.

| rank | lever | stage | evidence | experiment | expected (hypothesis) |
|---|---|---|---|---|---|
| 1 | Decoder SWA bounded replay ON for the PD prefill (and decode) | P compute | ON in vLLM P log, OFF in PD-A (auto-False on ROCm PD) [FH MS/VC]; explicit flag passes the validator for PD-A's shape [FH MS §0.1]; DeepSeek: "nearly halving total prefill computation" [FH PM §2.1]; GB300 SGLang PD recipe sets it [FH IX §4]; upstream "PD on ROCm has not been run with it" [FH]; crash known only with HIP breakable prefill graph (#51277), which PD-A does not use [FH PM §5.2] | `PD_BOUNDED_REPLAY=1` (onectr passes it to P and D), same c as the baseline; pd_smoke for garbage output; FAST 1200 s | P uncached tok/s per GPU rises well above 17.5k back-to-back; if P is the limiter, score rises with it. Size unknown. Correctness risk on ROCm PD is real. |
| 2 | Load P to saturation and remove the DP1 transfer failure | load / transfer | c256 runs 112 in flight, no deep queue, P at 88% of back-to-back [FH/2H RD]; DP1 failed transfers half the window [FH] | c256 clean replicate on crusoe (one container), then c512 on the same servers | Clean run removes the DP1 loss (size unmeasured); at c512 P reaches its back-to-back rate (~+10-15% P throughput [2H from 88%]), and the queue counters name the bound. |
| 3 | Prefill shape: smaller prefill instances (2 x DEP2 instead of 1 x DEP4), D DEP4 unchanged | P compute / P:D | DeepSeek: smallest prefill EP/DP [FH PM §2.1]; GB300 SGLang PD uses 7-9 x DEP2 prefill [FH IX §4]; all 4 PD-A P ranks share the 0.92 s gap (DP sync) [FH RD]; KB: PP4 prefill removed DPA-imbalance queueing on GLM (+8.8%) [FH KB]; TP2 DPA colocated works on this image [FH resume] | 2 P servers (GPUs 0-1, 2-3, TP2 DPA2 EP2) + D TP4 DPA4 EP4 (4-7) in one container, router with 2 prefill workers | P batch cadence per GPU improves (less DP sync, smaller EP); unknown sign until measured. |
| 4 | P:D ratio > 1 (needs TP2 decode fixed or 2 nodes) | P:D | D at ~30% of rows, 0.17 KV [FH]; TP2 decode dies (Triton HIP 209) [FH resume]; matching public bug #51758 [FH PM, link 2H] | after rank 1-3: driver check + TP2 decode bring-up at lower mem-fraction; then P6D2 | Only pays once P rate is fixed; per-GPU score rises if D stays under-used. |
| 5 | a4w4 prefill MoE for DSv4.1 in SGLang | P compute | vLLM lever, part of 463,531 -> 486,737 [FH L]; SGLang has A8W4 only [FH MS §0.6] | port aiter a4w4 path (vLLM `fused_moe/config.py:1449-1469`); op-level A/B on P shapes first (KF 1.5x bar applies to e2e hand-off) | Single-digit % on P MoE time [2H by analogy to vLLM]; needs the P trace to size. |
| 6 | Prefix locality: Infera Rust router (kv-aware + session affinity) and/or P HiCache host tier | P cache hit | +29% vs +19% uncached overrun; vLLM gets 0.568 of hits from UMBP [FH RD]; Infera router already speaks SGLang bootstrap [FH VC G5]; GB300 uses HiCache + 14400 s session affinity [FH IX] | after P is saturated: A/B router (needs DSv4.1 render parity probe) or `--enable-hierarchical-cache` on P | ~5-10% fewer uncached tokens per request [2H]; more if GPU radix ages out at higher c. |
| 7 | Decode admission/routing cleanup: drop D rank pinning (load-aware D), MR/graph bs above 64/rank, `--swa-prefix-tails 0` on D, stream-interval > 1 | D | D round-robin pinned, KV-blind [FH VC G6]; 110 GiB/rank of tails unusable on D [FH/2H MS]; GB300 uses stream-interval 32, extra slots 256 [FH IX] | only when D running approaches its cap | No effect expected while D runs 20/rank [2H]; needed for c >= 512. |
| 8 | FOOWW (`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`) | P cache | +5.4..+6.3% colocated hybrid-SWA Muse [FH KB]; set in IX AMD DSv4 disagg recipe; not set in PD-A [FH KB]; resolved value in our image unknown | cheap env A/B, after first resolving whether the env is read in 6be0d75 | unknown on DSv4.1. |
| 9 | Transfer path: MoRI shard key / Mooncake, optimistic prefill, decode radix | transfer | code facts only [FH SC]; decode radix for V4.1 needs unified KV, which V4.1 rejects (#51960) [FH PM §6] | only if `#inflight-req` / `#transfer-req` become the deep queue | none expected at current queue states [2H]. |
| 10 | Kernel stack (AMD open PRs #51265-#51269, #52769, #52770, #53023; V41 KV layout) | P/D compute | each +1-6% at c128-c256 colocated, authors' numbers [FH PM §3] | after a P trace names the hot ops | additive gains unproven [2H]. |

---

## 5. First experiment plan (crusoe v3-070, job 314972, 8x MI355X, until 15:20Z 11-27)

**Container layout.** crusoe denies `--pid=host` [FH context_backup:19]. Two engine containers on one node fail: on
v3-070 the second container (s2b/s2c, GPUs 4-7) died in `ncclCommInitRank` with `HIP failure: 'invalid argument'`, and its
ranks had PIDs 434-437, the same PIDs as the running first container (s2-v3070-1127) (synth read, crusoe
`runs/s2b-v3070-1127-g47/server.log`, `runs/s2-v3070-1127/server.log`) [FH]. That matches the KB root cause (ROCr per-PID
socket name collision; workaround `DECODE_PID_OFFSET=30000`, 3/3 on GLM) [FH KB §3.6; link 2H]. The path we use:
**one container, P + D + router as processes** (`scripts/sgl/s3_pd_onectr.sh`, ROCR_VISIBLE_DEVICES per engine) [FH,
synth read]. It is already queued: `runs/chain/chain_s3o.sh` waits for the s2 baseline, then launches
`s3o-v3070-p4d4-c256` with MoRI ionic_0..3 [FH synth read]. One-container PD has not yet completed a run (the chain had not
fired at 05:12Z) [FH]. Fallback if it fails: `DECODE_PID_OFFSET=30000` with two containers.

**Counters to collect on every run** (queue time-split, llm-pd-bottleneck-finder five states):
- `/metrics` dumps of P (:6100) and D (:6200) before warmup, at profiling start, and after: `sglang:num_queue_reqs`,
  `num_prefill_bootstrap_queue_reqs`, `num_prefill_inflight_queue_reqs`, `num_decode_prealloc_queue_reqs`,
  `num_decode_transfer_queue_reqs`, `num_running_reqs`, `token_usage`, `per_stage_req_latency_seconds{stage}`,
  `queue_time_seconds`, `kv_transfer_{latency_ms,total_mb,speed_gb_s}`, `scheduler_stage_seconds_total`,
  `num_transfer_failed_reqs_total`, `uncached_prompt_tokens_histogram`, `cache_hit_rate`, `spec_accept_length`
  [FH SC §2]; plus a 5 s scrape of the gauges per DP rank over the scored window.
- server.log Prefill/Decode batch lines (`#queue-req`, `#inflight-req`, `#new-token`, `#cached-token`, `#running-req`,
  `#transfer-req`, gen throughput) -> `extract_pd_stats.py`, `sgl_batch_stats.py`, `sgl_prefill_busy_rate.py`.
- aiperf `profile_export_aiperf.json` (+ `profile_export.jsonl` for lane timelines), `server_args` from the log
  (verify bounded replay / tails / MR actually took), `rocm-smi` busy per GPU every 5 s.
- Once per config: a P-side torch profile of a few batches in steady state (`/start_profile` on :6100).

| # | run | GPUs / topology | conc, window | question it answers | decision |
|---|---|---|---|---|---|
| 1 | `s3o-v3070-p4d4-c256` (queued) PD-A one container, MoRI ionic_0..3 | P TP4 DPA4 EP4 0-3, D TP4 DPA4 EP4 4-7 | c256, FAST 1200 s | crusoe baseline for PD-A; does one-container bring-up work; does the DP1 flush failure recur; first P trace | baseline for 2-5; if DP1 failures recur, chase the rail first (first non-flushed error, ionic counters) |
| 2 | same servers, second client point | same | c512, FAST 1200 s (warm servers; compare to run 1 with the run-order caveat, KB 7.6-12.6% fresh/warm on GLM) | P-bound or load-limited: P `#queue-req` and D running vs run 1 | if P queue deepens and D flat -> P-bound, go to 3; if both rise -> raise c further in later runs |
| 3 | PD-A + `PD_BOUNDED_REPLAY=1` (P and D) | as 1 | c at the saturating point from 2 (c512 if undecided), FAST 1200 s, fresh start | rank-1 lever: P uncached tok/s per GPU and P batch cadence with replay on; pd_smoke output check | keep if P rate rises and outputs are sane; profile P again |
| 4 | prefill shape: 2 x P (TP2 DPA2 EP2 on 0-1, 2-3) + D TP4 DPA4 EP4 4-7, best replay setting from 3 | 4 : 4 | same c, FAST 1200 s | rank-3 lever: P cadence per GPU, DP-sync effect | keep the better P shape |
| 5 | 3600 s official run of the best of 1-4 | best | best c, 3600 s | number comparable to 503,150 / 493,800 | report; next round: a4w4 port, router/HiCache, P:D > 1 |

Time budget [2H]: startup ~8-10 min + warmup ~17 min (aiperf warmup in s3a10f took 01:06-01:23) + 20 min per FAST point
-> ~45-50 min per fresh FAST run; runs 1-4 plus a 3600 s run (~85 min) fit before 15:20Z only if the s2 baseline ends
on time and no bring-up fails. If time runs short, drop run 4 before run 5.

---

## 6. Open questions (each with the measurement that settles it)

1. What fills SGLang's ~0.92 s per 16k P batch (attention / MoE / indexer / comm / DP sync / CPU)? -> P torch/rocprof trace (run 1).
2. Is PD-A P-bound or load-limited, and why are 56% of lanes idle at c256? -> run 2 queue counters; per-lane timelines from `profile_export.jsonl`.
3. Does bounded replay run correctly and how much P work does it remove in SGLang PD on ROCm? -> run 3 + output check.
4. Cause of the DP1 "Work Request Flushed Error" and its cost to the 136,868 score -> first non-flushed error lines on P/D DP1, ionic counters; clean replicate (run 1).
5. Is the TP2 PD decode death (Triton HIP 209) the KFD NIC-pinned VRAM double count (#51758)? -> `amdgpu` driver version on v3-070; TP2 decode bring-up at lower mem-fraction.
6. Does the one-container layout cost throughput vs two containers (shared PID namespace, one cgroup)? -> one A/B with `DECODE_PID_OFFSET=30000` two-container layout at the same config, if time allows.
7. R19 (llying shared-expert overlap) result -> newer push to `dev/pd_opt/vllm_dsv41_agentx`.
8. Are AMD's ~400k colocated DEP2 + HiCache numbers (#52769) per GPU over 3600 s? -> ask the author or reproduce; if yes, colocated DEP2 x4 is a competing baseline to PD on this hardware.
9. SGLang P inflight Little's-law mismatch (1.8 s implied vs 0.78 s measured) -> MoRI per-transfer completion vs P retire timestamps.
