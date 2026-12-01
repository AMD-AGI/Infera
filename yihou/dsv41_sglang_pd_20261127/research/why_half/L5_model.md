# L5 - Model structure and compute per uncached prefill token (why SGLang PD < 1/2 of vLLM PD)

Date 2026-11-29. Read-only: code reads, crusoe login-node greps of server logs (no compute node, no docker), arithmetic.
Builds on `../model_structure_impl.md` (MS), `../../../dsv41_vllm_pd_20261119/research/model_arch.md` (MA), `../llying_latest.md` (LL).
Tags: [FH] read by me at the pointer; [2H] arithmetic / inference / second-hand. `S` = SGLang 6be0d75 extract
`dsv41_sglang_pd_20261127/debug/sgl6be/python/sglang/`; `V` = `dsv41_vllm_pd_20261119/source/vllm` @ 7a62ca0.
`NFS` = crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/` (read via `spur_remote.sh`).

---

## 0. Summary (what was measured / read; no mechanism claimed beyond the evidence)

1. **Score decomposition (P-side, input = ~99% of score).** score/GPU ~= (uncached prefill tok/s per P GPU) / (uncached
   fraction of input) x (P GPUs / all GPUs).
   - vLLM R14: 42.8k [FH LL §3 steplog] / 0.0429 [2H LL §3] x 2/4 = ~499k (measured 503,150).
   - SGLang s6-p16d8 c1536: **30.0k** [FH, my log sum §3.1] / **0.0898** [2H: 478.4k computed tok/s / (43.14 qps x 123,534.5 ISL)]
     x 16/24 = ~223k (measured 223,694.9).
   - Ratio 503,150 / 223,695 = 2.25x = **1.43x (compute rate per P GPU) x 2.09x (uncached tokens per input token) x 0.75x
     (P share of GPUs)** [2H; product 2.24].
   - So the per-token compute gap (this lens) is 1.43x; the larger factor, 2.09x, is how many tokens per request must be
     computed at all (SGLang ~11.1k uncached tokens/request vs vLLM ~5.4k [2H]). The 2.09x is outside this lens (cache/router);
     flagged in §6.
2. **Theoretical work per uncached prefill token with decoder SWA bounded replay ON: ~19 GFLOP** (FP4 routed 8.49, FP8 dense
   7.19, sparse MLA 1.54, FP4 indexer 1.47 at t~120k, decoder tail 0.2-0.4) [2H from MA shapes]. Same model work in both
   engines (both run bounded replay on P; both tails are 128 tokens) [FH §2].
3. **Ideal per-GPU prefill rate at MI355X peak: ~320k tok/s (a4w4) / ~252k tok/s (a8w4, if FP8xFP4 MFMA runs at FP8 rate)**
   [2H]. Measured: vLLM 42.8k = 13.4% of the a4w4 ideal (0.82 PFLOP/s effective); SGLang 30.0k = 9.4% of the a4w4 ideal,
   11.9% of the a8w4 ideal (0.57 PFLOP/s) [2H]. Both are far from compute-bound at peak.
4. **Per 16,384-token full chunk per GPU: SGLang ~527 ms (32.2 us/token), vLLM ~347 ms (21.2 us/token)** [FH logs; cadence
   definitions close but not identical]. vLLM's own profile puts 42% of P GPU time in RCCL AG+RS [FH LL §3]. SGLang has no P
   trace; the extra ~11 us/token is **unattributed**.
5. **Bounded replay measured on SGLang P**: OFF 17.3k tok/s/GPU (938 ms per 16k batch) vs ON 30.8k (527 ms) = 1.78x [FH
   §3.2]; the FLOP model predicts 1.94x (37.0 vs 19.1 GFLOP/token) [2H].
6. **a4w4 vs a8w4 measured on SGLang P**: a4w4 (FlyDSL afp4_wfp4) P rate 28.9k / 29.5k vs a8w4 30.9k / 31.3k tok/s/GPU on the
   same two nodes, i.e. a4w4 5-6% slower per P GPU [FH §3.2]. In vLLM a4w4 is a kept lever (llying R5) [FH LL §1].
7. **Differences in kind** (§4): (a) MoE collective group 4 (EP4, all-gatherv + reduce-scatterv, bf16) vs 2 (MoE-TP2,
   AG + RS, bf16); both are DP attention + lockstep MoE collective, so "DP attention" is not itself a difference in kind;
   (b) EP (expert ownership -> expert-load imbalance possible) vs MoE-TP (every expert split, no expert imbalance);
   (c) routed-expert precision path a8w4 vs a4w4; (d) KV record V4 1632.5 B vs fp8 rows 1450 B (+12.6% KV bytes; no measurable
   compute effect expected, P capacity not limiting: 82.5M tokens/rank); (e) encoder SWA bounded replay unavailable on SGLang
   PD prefill on ROCm -> radix hits are usable only where an SWA prefix tail survives; (f) spec decode on P costs ~nothing in
   either (tail-only draft KV projection).

---

## 1. Model facts used (from MA / MS, re-checked where cited)

- 40 backbone layers + 3 DSpark; hidden 5120; 64 heads, MQA latent 512 (448 NoPE + 64 RoPE); 384 routed experts top-6 +
  1 shared, moe_intermediate 2304; one routed expert 35.39M params; per backbone layer: attention 126.6M, shared + router
  37.4M, routed active 212.3M [FH MA §1.1, §2 (calc.py over safetensors headers)].
- compress_ratios: 0 (L0, L1), 2 (L2-19), 1 (L20-39); kv sources [2,8,14,20]; index sources [2,8,14,20,24,28,32,36];
  L20 is candidate source (2048 x 8 blocks) [FH MS §1; config.json].
- CED: encoder L0-19, decoder L20-39; decoder global KV = layer-20 compressor over H_20 [FH MA §1.3; TR p.7-9].
- Decoder SWA bounded replay: layer 20 writes its compressed KV for every token; the rest of layer 20 and layers 21-39 run on
  each request's last 128 tokens. vLLM: `V/vllm/models/deepseek_v41/amd/model.py:713-752` + startup log [FH MS §0.1].
  SGLang: `S/srt/models/deepseek_v4.py:4010-4030`, `deepseek_v4_replay_tail.py` [FH MS §0.1]; enabled in s6 by
  `--enable-decoder-swa-bounded-replay` on P [FH NFS `s6-p16d8/p0/cmd.txt`].
- Engram L1, L14: 2 x 24 rows x 264 B = 12.7 KB per token from host memory; wkv 6144->25600 FP8 (0.315B params) [FH MA §1.5].
- mHC: residual 4 x 5120 per token, `hc_*_fn` [24, 20480] fp32 per sublayer [FH MA §1.1].

## 2. FLOPs per uncached prefill token (bounded replay ON), and bytes

Assumptions [2H]: uncached tokens sit at the end of a long cached prefix (AgentX multi-turn), position t ~ 120k; top-k 512 is
full (t >> 1024); FLOP = 2 x MACs; GEMM count from active params.

| component | formula | GFLOP/token | precision (SGLang / vLLM) |
|---|---|---|---|
| routed experts, encoder L0-19 | 2 x 20 x 6 x 35.39M | 8.49 | MXFP8 act x FP4 w (a8w4) / FP4 x FP4 (a4w4) on P |
| dense (attn q/kv/o, shared expert, router), L0-19 | 2 x 20 x (126.6M + 37.4M) | 6.56 | FP8 block-32 |
| Engram wkv L1, L14 | 2 x 0.315B | 0.63 | FP8 |
| sparse MLA core, L2-19 (18 CSA) + L0-1 (SWA only) | 18 x 64 x (128+512) x 512 x 4 + 2 x 64 x 128 x 512 x 4 | 1.54 | aiter/OPUS sparse prefill (SGLang) / aiter Triton sparse MLA (vLLM) |
| indexer full scan, L2/8/14 (ratio 2: t/2 keys) | 3 x 32 x 128 x 2 x t/2, t = 120k | 1.47 | MXFP4 |
| decoder tail (L20-39 + L20 full-N indexer + 4 reindex) on 128 tokens/request | ~18.3 GFLOP x 128 / U | 0.21 (SGLang, U ~11.1k) / 0.42 (vLLM, U ~5.4k) | mixed |
| layer-20 compressor + index-K for every token, ratio-2 compressors | 5120x512 class projections | < 0.03 | BF16 |
| **total** | | **~18.9 (SGLang) / ~19.1 (vLLM)** | |

- Without bounded replay: all 40 layers on every token -> ~37.0 GFLOP/token (ratio 1.94x) [2H, same script].
- MA's own estimate: 15.8 GFLOP GEMM + ~1.5 attention + ~0.6 indexer (the 0.6 averages over a fresh prompt's causal positions;
  for an AgentX tail at t ~ ISL the indexer is ~1.5) [FH MA §4.3; 2H].
- Bytes per token, at 16k-token chunks [2H]:
  - Weights are amortized per step: routed weights read per step per GPU ~72 GB (SGLang EP4: 288.78 GB / 4; decoder tail tokens
    still touch most experts) vs ~144 GB (vLLM MoE-TP2: half of every expert, all 40 layers) -> ~9 ms vs ~18 ms at 8 TB/s per
    step, i.e. ~2% / ~5% of the measured step. Not the limiter at this chunk size.
  - KV written per uncached token: SGLang V4 record 1632.5 B, vLLM fp8 rows 1450 B [FH/2H MS §0.3]; negligible vs compute.
  - Engram 12.7 KB/token host gather: 30k tok/s -> ~0.38 GB/s per GPU [2H]. SGLang with `placement=cpu, replication=per_node`
    gathers rows directly from the shared host table per rank, **no collective** (`S/srt/layers/engram.py:1229-1241`, the
    `_shared` branch precedes the DP all-reduce branch) [FH] - this closes MS open question 6. s6 log: `EngramConfig(placement='cpu',
    replication='per_node', lookup='auto')` [FH NFS s6-p16d8/p0/server.log]. Gather latency per step: not measured.
- MoE collective bytes per own token [2H]: AG + RS of bf16 hidden over 20 encoder layers. Per link per own token:
  20 x 2 x 5120 x 2 B = 410 KB in both stacks (vLLM: 1 peer over 1 xGMI link; SGLang: 3 peers over 3 links, each peer gets
  the same 10.2 KB per op). At llying's measured 53.9 GB/s per direction on the vLLM pair (LL §3) that is ~7.6 us/token, close to
  vLLM's measured comm share (42% of ~21-23 us = ~9 us/token) [2H]. vLLM's 168 MB step message = 16,384 x 5120 x 2 B (bf16)
  [2H, matches LL §3]. SGLang's gather leg can be fp8 (`SGLANG_ENABLE_DP_GATHER_FP8`, default False, accuracy-gated; RS stays
  bf16) [FH `S/srt/environ.py:1081-1088`]. How RCCL routes a 4-rank all-gatherv / reduce-scatterv over the 8-GPU xGMI mesh
  (ring over 1 link vs direct over 3) and SGLang's actual comm time: **not measured**.

## 3. Measured prefill rates

### 3.1 SGLang s6-p16d8 c1536 OFFICIAL, window 21:40:18-22:40:18Z (3600 s), all 16 P ranks [FH]
Command: `grep "Prefill batch" <run>/p*/server.log | awk` summing `#new-token`, `#cached-token`, per-DP batch counts in the
window (NFS `s6-p16d8/{p0,p1}`, `s6-p16d8-b/p2`, `s6-p16d8-c/p3`).

| engine | uncached tok in window | tok/s per GPU | batch-level hit | batches per DP rank | mean tok/batch |
|---|---|---|---|---|---|
| p0 | 432,552,847 | 30,038 | 0.9120 | 6,919-6,946 | 15,553-15,637 |
| p1 | 432,693,760 | 30,048 | 0.9115 | 6,931-6,999 | 15,503-15,653 |
| p2 | 427,441,104 | 29,683 | 0.9132 | 6,844-6,925 | 15,281-15,639 |
| p3 | 429,373,141 | 29,818 | 0.9073 | 6,882-6,962 | 15,404-15,568 |

- Mean over 16 P GPUs: 29,897 tok/s; total 478.4k uncached tok/s [2H].
- Chunk per rank: 65536 / attn-DP 4 = 16,384 tokens [FH s6 p0 log "chunked prefill size is adjusted from 65536 to 16384"];
  same chunk size as vLLM's 16,384-token eager steps [FH LL §2].
- p0 window: 85.7% of batches >= 16,000 tokens; mean `#queue-req` 13.5 per rank; 2.37 seqs per batch; per-second balance proxy
  sum/(4 x max) over DP ranks 0.913 (second-granularity bucketing; a proxy, not a per-step measurement) [FH same grep].
- Cadence: 3600 s / ~6,930 batches = ~519 ms per batch per rank [2H].
- Uncached tokens per request: 478.4k / 43.14 qps = **~11.1k** [2H]. (`#new-seq` sums to ~73 seq/s over 4 engines vs 43.14 qps,
  so `#new-seq` counts chunks/continuations, not requests [2H].)

### 3.2 SGLang single-node P4D4 FAST runs: per-minute P rate in P-saturated minutes (mean `#queue-req` >= 20 per line) [FH]
Command: per-minute sums of `#new-token` over the 4 DP ranks of `NFS/<run>/p0/server.log`, minutes with mean queue >= 20.

| run | change | sat. minutes | tok/s/GPU p50 (p10-p90) | batch ms per rank p50 | ledger score |
|---|---|---|---|---|---|
| s3n-v3215b-gem85-c768f | bounded replay OFF | 58 | **17,339** (16,384-17,749) | **938** | 107,109.3 |
| s3r2-v3215b-gem85-br-c768f | bounded replay ON | 37 | **30,839** (24,849-33,041) | **527** | 175,109.6 |
| s4a-v3021-a8w4ref-c768f | a8w4 (ref) | 38 | 30,856 (26,761-33,041) | 531 | 186,197.7 |
| s4b-v3021-a4w4p-c768f | a4w4 P MoE | 39 | 28,881 (21,026-31,129) | 561 | 187,875.3 |
| s4a-v3219-a8w4ref-c768f | a8w4 (ref) | 38 | 31,311 (23,484-32,768) | 523 | 183,690.8 |
| s4b-v3219-a4w4p-c768f | a4w4 P MoE | 40 | 29,544 (24,030-31,403) | 550 | 176,342.1 |

- Bounded replay: 938 -> 527 ms per 16,384-token batch = 1.78x [2H]; FLOP model 1.94x [2H §2].
- a4w4 on SGLang P: -6.4% (v3-021) / -5.6% (v3-219) P rate vs a8w4 on the same node [2H]. The a4w4 path was
  `SGLANG_USE_AITER_MOE_GU_ITLV=0` -> FlyDSL afp4_wfp4 kernels [FH `results/s3g-v3215/README.md` s3y entry]. Score deltas on these
  FAST runs are mixed (+0.9% / -4.0%) [FH ledger].

### 3.3 vLLM (llying R14 c704 and our R5 repro c640) [FH LL §3]
- Uncached prefill tok/s per P GPU: 42,865 / 42,822 (R14), 39,190 / 40,199 (repro); step cadence R14 mean 332 ms, p50 347 ms,
  tokens/step mean 14,469, p50 16,384, 3.5 reqs/step.
- P GPU-time (R14 rank 0, 5.38 s torch profile): comm 2,281 ms = 42%, routed MoE a4w4 GEMM ~830 ms (15.4%), sparse MLA 256 ms
  (4.8%), shared expert ~250 ms (4.7%); R1 c768 profile "GPU 100% busy, no overlap" [FH LL §3].
- Uncached fraction of client input 4.29% (R14) -> at ISL ~126k ~5.4k uncached tokens per request [2H].

### 3.4 Like-with-like per-token GPU time (16,384-token full chunk, one GPU) [2H on FH numbers]

| | vLLM R14 | SGLang (s3r2/s4a full batch) |
|---|---|---|
| time per full chunk | 347 ms (steplog p50 cadence) | 523-531 ms (per-minute cadence, saturated minutes) |
| us per uncached token | 21.2 | 32.2 |
| of which comm (AG+RS) | ~8.9 us (42%) [FH profile share] | not measured |
| routed MoE GEMM | ~3.3 us (15.4%) -> ~2.6 PFLOP/s on 8.49 GFLOP (26% of MXFP4 10 PF) | not measured |
| sparse MLA | ~1.0 us (4.8%) | not measured |
| shared expert | ~1.0 us (4.7%) | not measured |
| everything else | ~7.0 us (33%) | not measured |
| ideal at peak (a4w4 / a8w4) | 3.12 us / 3.97 us | same model work |

Definition caveats: vLLM cadence is from llying's steplog (step start to start); SGLang cadence is 60 s x 4 ranks / batches
logged per minute (includes scheduler gaps). The profile shares are from one 5.38 s window on rank 0.

## 4. Theoretical rate vs measured

MI355X peaks used [2H, second-hand: `dsv41_kf_20261120/source/aklr/harness/skills/kb/gemm/mainloop.md:337` "2.5 PFLOP/s
bf16/fp16, 5 PFLOP/s fp8, 10 PFLOP/s MXFP4/MXFP6; 8 TB/s HBM"; FP8 scaled-MFMA 4.9 PF and bf16 2.45 PF measured by a probe in
`.../kb/triton/gemm.md:504` and `attention.md:543`]. Web lookup was not available in this session.

| | a4w4 routed | a8w4 routed (if FP8xFP4 runs at FP8 rate) |
|---|---|---|
| routed 8.49 GFLOP | 0.85 us | 1.70 us |
| dense FP8 7.19 GFLOP @ 5 PF | 1.44 us | 1.44 us |
| sparse MLA 1.54 GFLOP @ 2.5 PF | 0.62 us | 0.62 us |
| indexer 1.47 GFLOP @ 10 PF | 0.15 us | 0.15 us |
| tail ~0.21-0.42 GFLOP | ~0.06 us | ~0.06 us |
| **ideal per token / per GPU rate** | **3.12 us -> ~320k tok/s** | **3.97 us -> ~252k tok/s** |
| at 40% / 30% of peak | ~128k / ~96k | ~101k / ~76k |
| measured vLLM 42.8k | 13.4% | (vLLM P runs a4w4) |
| measured SGLang 30.0k | 9.4% | 11.9% |

- The FP8xFP4 MFMA rate on gfx950 (whether a8w4 runs at the FP8 or the FP4 rate) is **not established** here; the a8w4 column
  is a bound under the FP8-rate assumption [2H].
- Neither engine is near a compute roof; vLLM itself spends 42% in comm. The theoretical calc therefore does not explain the
  1.43x per-token gap; it bounds the headroom (~3-10x) for both.

## 5. Differences between the two implementations in kind

| # | item | SGLang s6 P | vLLM llying P | evidence | effect measured? |
|---|---|---|---|---|---|
| K1 | decoder SWA bounded replay | ON (`--enable-decoder-swa-bounded-replay`) | ON (default) | [FH s6 cmd.txt; MS §0.1] | same in kind now; SGLang ON vs OFF = 1.78x P rate [FH §3.2] |
| K2 | encoder SWA bounded replay (replay last 128 tokens of a hit that lacks SWA) | **rejected** for "DP attention on ROCm" and "PD prefill on ROCm" (`S/srt/arg_groups/deepseek_v4_hook.py:397-405`) -> "a prefix is reusable only while its last sliding_window tokens still hold SWA slots" (`S/srt/model_executor/pool_configurator.py:1478-1480`); s6 P `prefix_tails=2048` per rank, swa_tokens 968,448 | `swa_bounded_replay` keeps SWA out of prefix caching and recomputes the hit's last window (`V/vllm/config/cache.py:381-386`) | [FH] | **no**: whether lost SWA tails truncate hits in s6 is not measured (see §6) |
| K3 | MoE parallel | EP4 over the 4 DP ranks, a2a none, `SGLANG_DP_USE_GATHERV=1` + `SGLANG_DP_USE_REDUCE_SCATTER=1` (all_gatherv + reduce_scatterv, bf16) | MoE-TP over 2 DP ranks, NCCL AG + RS (bf16, 168 MB per step) | [FH s3_pd_lib.sh:97-98; `S/srt/layers/dp_attention.py:893-905`; LL §2-3] | vLLM comm 42% [FH]; SGLang comm share unknown |
| K4 | expert placement | each rank owns 96 experts -> per-step work = load of its experts (routing skew -> imbalance, step waits for the slowest rank) | each rank holds half of every expert -> no expert-load imbalance | [2H from K3] | **no** (needs per-rank expert token counts) |
| K5 | MoE GEMM shapes per step (full chunks) | 65,536 global tokens x 6 / 384 = ~1,024 tokens per expert, full N 2x2304 on owner | 32,768 x 6 / 384 = ~512 tokens per expert, half N 2x1152 | [2H] | no |
| K6 | routed MoE precision on P | a8w4 aiter `fused_moe` (a4w4 FlyDSL path measured 5-6% slower) | a4w4 (`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`) | [FH MS §0.6; §3.2; LL §2] | SGLang a4w4: measured, slower; kernel-level comparison of the two a4w4 paths not done |
| K7 | shared expert | `--enforce-shared-experts-fusion` passed but fusion refused under EP ("Expert parallelism keeps only a slice ... cannot be appended") ; env `SGLANG_SHARED_EXPERT_TP1=1`, `SGLANG_DP_SHARED_EXPERT_LOCAL=1` | separate, ~4.7% of P time; R19 overlap test pending | [FH s6 p0 log 20:48:22; s3_pd_lib.sh:97-98; LL §2] | SGLang share unknown |
| K8 | attention DP group | DP4 attention, lockstep MoE collective over 4 ranks | DP2 attention, lockstep MoE collective over 2 ranks | [FH] | per-second balance proxy 0.913 on s6 p0 [FH §3.1]; per-step skew not measured |
| K9 | KV record | V4 585 B pages for SWA and both compressed caches + MXFP4 indexer 68 B -> 1632.5 B/global token; V41 (890 B) available on gfx950, not used | fp8_e4m3 plain 512 B rows + MXFP4 68 B -> 1450 B | [FH/2H MS §0.3] | compute: negligible [2H]; transfer: 202 MB vs 183 MB per 123.5k/126k-token request (1.1x) [2H]; P capacity 82.5M tokens/rank (s6 p0 `max_total_num_tokens=82510336`) vs vLLM P 38.5M + UMBP host tier [FH] |
| K10 | spec decode on P | DSpark: draft KV injected from target hidden; under bounded replay the hidden/token_indices are the tail rows only (`S/srt/models/deepseek_v4.py:5160-5204`, `S/srt/speculative/dspark_components/dspark_worker_v2.py:841-876`); projection = main_proj + 3 wkv on <=128 rows/request | DSpark context KV precomputed per draft layer (`V/vllm/models/deepseek_v41/amd/dspark.py:158-190`), `rejection_sample_method=block` | [FH] | cost per uncached token ~0 in both [2H] |
| K11 | Engram lookup | per-rank direct gather from shared host table, no collective | cpu_offload pinned host, HIP VMM | [FH engram.py:1229-1241; LL §2] | per-step lookup time unknown in SGLang |
| K12 | sparse attention prefill kernel | OPUS sparse prefill (>= 1024 rows) / aiter_sparse | aiter Triton `_sparse_mla_fp8` | [FH MS §1.2] | vLLM 4.8% of P time; SGLang unknown |
| K13 | P scheduler | Python loop, `process_batch_result` blocks on `copy_done.synchronize()`, <= 2 forwards in flight | vLLM V2 runner | [FH BASELINE §3a / SC §1.2] | not measured as GPU idle |

## 6. Open questions and the measurement that settles each

1. **Where the extra ~11 us per uncached token goes on SGLang P** (32.2 vs 21.2 us at a 16,384-token chunk) -> one torch/rocprof
   trace of a P rank in steady state at c1536 (several consecutive 16k batches on all 4 DP ranks): split into MoE GEMM, dense GEMM,
   sparse MLA, indexer, gatherv/reduce-scatterv, mHC, Engram gather, GPU idle between forwards. vLLM's split (§3.4) is the reference.
2. **SGLang EP4 collective time vs vLLM's 42%** -> same trace; plus an RCCL bench of 4-rank all_gatherv/reduce_scatterv with
   16,384 x 5120 bf16 per rank on the P GPU set (0-3 or 4-7) vs llying's 2-rank 53.9 GB/s.
3. **Expert-load imbalance under EP4** -> per-rank routed-token counts per layer per step (SGLang expert distribution recorder,
   or a log of `topk_ids` histograms over one window); compare max/mean rank load.
4. **FP8xFP4 MFMA rate on gfx950 and why SGLang's a4w4 path is slower** -> MoE microbench at the s6 shape (16,384 tokens/rank,
   EP4, 96 local experts) for aiter a8w4, FlyDSL afp4_wfp4, and vLLM's aiter a4w4 kernels; per-kernel time in the P trace.
5. **The 2.09x uncached-tokens factor (outside this lens, largest term)**: SGLang ~11.1k uncached tokens/request vs vLLM ~5.4k;
   batch-level hit 0.907-0.913 vs vLLM server 0.979 and trace theory 0.9676 [FH ledger/LL]. P capacity is not short
   (82.5M tokens/rank vs ~96 live sessions/rank x 123.5k = ~11.9M [2H]). Candidates in the record, none measured: router
   session-to-P-rank affinity (sgl router `--dp-aware` vs vLLM X-Session-ID affinity, BASELINE §2), SWA prefix-tail loss
   truncating hits (K2), page granularity (256 vs 128 tokens). Settles with: per-request `cached_tokens` vs the trace's
   theoretical prefix per turn (aiperf `profile_export.jsonl` + server per-request logs), split by "same P rank as previous
   turn" and by "SWA tail present".
6. **Decoder-tail cost at chunk boundaries**: whether SGLang/vLLM run the 128-token decoder tail on every chunk of a request or
   only on its last chunk -> code read of `deepseek_v4_replay_tail.py` tail selection vs `amd/model.py:713-752`; affects the
   0.2-0.4 GFLOP/token tail term only.
