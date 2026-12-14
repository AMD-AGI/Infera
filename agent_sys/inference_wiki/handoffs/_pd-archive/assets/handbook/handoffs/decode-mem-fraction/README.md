# Decode --mem-fraction-static

## Purpose

**What it is.** `--mem-fraction-static` (sglang server arg) on the **decode** leg of a PD-disaggregated deployment. It
sets the static memory budget that sizes the decode KV pool (`max_total_num_tokens` per attention-DP rank). On GLM-5.2 it
was the only cheap way found to add device KV on the decode leg while keeping MTP. KV capacity grows linearly with the
fraction. Each step of 0.01 also takes the same amount out of the memory left after CUDA-graph capture. The runtime
draws on that memory: on the DCP4 decode the consumer was measured as caching-allocator growth; on the DPA4 decode what
consumed it before the aborts was not measured.

**Bottleneck it addresses.** The decode leg is **KV-capacity bound** at the operating concurrency:
- token usage near 0.9-1.0 for a large part of the run;
- requests wait in decode pre-allocation (prealloc-wait fraction high);
- the decode runs fewer requests per rank than its step could serve.

It does nothing when the decode step is compute-bound, or when usage is low, as at low concurrency.

**Transferability:** [agnostic] rule (linear capacity, cost = runtime headroom, raise only where KV binds, re-validate
after every memory-changing change). [specific] values (0.92 / 0.93 / 0.95 / 0.96, GB per 0.01, the OOR thresholds)
belong to GLM-5.2-MXFP4 on MI355X with this image, layout and MTP depth.

**Takeaway for a new model.**
1. Sweep the decode fraction decode-solo to get the capacity line (tokens per 0.01) and the free memory after graph
   capture.
2. Under the real workload at the operating concurrency, check whether KV binds: prealloc-wait fraction and token usage
   per rank.
3. If it binds, raise the fraction one step at a time. Run each step as a full-length run with a guard that stops the
   client on `HSA_STATUS_ERROR_OUT_OF_RESOURCES`. Replicate before you keep it.
4. Re-test after every change that moves graph or runtime memory: MTP depth, custom all-reduce, decode kernels, graph
   batch set, prefill chunk size (it moved decode admission).

On GLM-5.2 (4+4 PP4 prefill -> DPA4 decode, AgentX):
- 0.92 -> 0.93 was neutral.
- 0.95 aborted at MTP K5 with custom AR + fused kernels. After the switch to K3 freed ~4 GB after capture, it gave
  +1.1 % (kept).
- 0.96 was neutral at C96 and +1.2 % single-run at C104 (unreplicated, qps flat).

## Tree position

- Parent handoff: `decode-kv-capacity` (Decode KV capacity: sizing and what binds it).
- Child handoffs: none (leaf).
- Sub-items covered inline (`## Sub-items`):
  - capacity line (decode-solo sweep);
  - v0.5.21 validation of 0.95;
  - the 4+4 stack ladder 0.92 / 0.93 / 0.95 / 0.96;
  - free-after-capture vs outcome;
  - DCP4 decode fractions;
  - the teammate's 3P1D result;
  - the mix-drift trap (llr2);
  - stage-file campaign layout.
- Cross-links (edges): `enabled-by -> mtp-depth`, `enabled-by -> draft-quantization`, `bounded-by -> hsa-oor-headroom`.
  Related nodes referenced in the text: `allocator-empty-cache`, `memory-accounting`, `decode-capacity-closed-doors`,
  `concurrency-sweep`, `noise-replicates`, `judge-beyond-score`, `decode-dpa-vs-dcp`.

## How to run

**Knobs**

| knob | where | values tried on GLM-5.2 | effect |
|---|---|---|---|
| `--mem-fraction-static <f>` | decode server args (in the kit: `DECODE_EXTRA_ARGS`) | 0.85 / 0.87 / 0.88 / 0.90 / 0.92 / 0.93 / 0.95 / 0.96 (0.97 capacity-only) | decode KV pool size; the memory left after capture shrinks by the same amount |
| `--cuda-graph-max-bs-decode`, `--cuda-graph-bs-decode` | decode | 64 (per rank), 80, explicit lists | no effect on KV capacity (the pool is sized before capture); changes runtime headroom (cap 80 at K5 aborted) |
| MTP depth (`--speculative-num-steps/-eagle-topk/-num-draft-tokens`) | both legs | 5/1/6 -> 3/1/4 | K3 verify graphs used less memory: ~4.1 GB more free after capture at the same fraction (see `mtp-depth`) |
| decode custom all-reduce, fused decode kernels | decode | on/off | at 0.92 the llr7 additions cost 143,424 KV tokens/rank together (computed; split not measured); custom AR alone at 0.95 on K3: 148,096 tokens/rank, 0.47 GB free (llr44 -> llr45) |
| empty_cache-on-low-memory patch | decode (local patch) | DCP4 only | needed above 0.85-0.87 on the DCP4 decode; see `allocator-empty-cache` |

**Procedure (suggested order; adapt it to the model)**

0. **Analysis before any GPU run** (cheap; details in `## Open directions`). From an existing run's decode log, read
   per-rank token usage, prealloc-wait fraction and `available_gpu_mem` after capture, and read the KV-sizing code path.
   If usage is low or prealloc-wait is ~0, a fraction step is very unlikely to move throughput and the run can be
   skipped; spend the budget on the stage that binds.
1. **Capacity line, decode-solo.** Start the decode alone at 2-3 fractions and grep the startup log:
   - `max_total_num_tokens=...` gives tokens per rank;
   - `available_gpu_mem=...` on the same line is the memory left after graph capture;
   - `Capture ... CUDA graph end ... mem usage=` gives the graph cost per graph type.

   Decode-solo capacity equals 1P1D capacity, because the pool is sized before any peer object exists (verified twice).
2. **Is KV binding?** Run the real workload at the operating concurrency and compute, per decode rank:
   - token usage mean/max;
   - prealloc-req mean and the fraction of samples > 0;
   - running mean/p90;
   - step p50.

   The kit's `bneck` parser does this from the `Decode batch` log lines. If usage is low or prealloc-wait is ~0, the
   knob is unlikely to help at this concurrency (it was neutral in every such case on GLM-5.2).
3. **One step up.** Change only the decode fraction (one variable vs a stated reference). Run a dryrun or argument diff
   against the reference launch.
4. **Run with a guard.** Run the full-length bench (3600 s here). Arm a watcher on the decode log for
   `HSA_STATUS_ERROR|Memory access fault|Fatal Python error` and for a stall (no `Decode batch` in 300 s), and have it
   stop the client. A dead decode otherwise keeps a closed-loop client running for nearly an hour (it happened: 55 min).
5. **Read:** score, qps, ISL mean, TTFT p50/p90, TPOT, decode step p50, prealloc-wait fraction, token usage, KV tokens
   and free-after-capture.
6. **Decision rule.**
   - **Keep:** score above the replicate band, qps up, prealloc-wait down, no OOR, and ideally a replicate.
   - **Neutral:** more KV with flat qps and score. Capacity no longer binds at this concurrency. Re-test after raising
     concurrency (`concurrency-sweep`).
   - **Reject:** any runtime OOR. One clean run is not proof of safety: 0.93 aborted on its ninth run at that fraction.
   - **Ambiguous:** score down but qps up and latency down while ISL moved. Do not reject; re-run (llr2).
7. **Re-validate** the fraction after every change that moves memory: MTP depth, AR, kernels, graph set, prefill chunk.

The guard (step 4) protects stability and the GPU budget; keep it. The rest is a minimum bar, not a checklist to
polish: extra metrics and argument-diff ceremony beyond what discriminates "KV binds" from "another stage binds" are
rarely worth the tokens.

`items/command` has the knob, the startup greps, the guard and the per-rank readout, with placeholders.

## Result

Score = AgentX total tok/s per GPU (8 GPUs, 4+4), 3600 s, A1 only, **simulated MTP acceptance** (3.61 at K5, 2.99 at
K3). Correctness was not evaluated: simulated acceptance is not correctness, and the later best stack garbles under real
acceptance for unrelated reasons (`best-stack-garble`). Run labels: `llrN` = one run of the 4+4 reproduction-and-tuning
series (prefill PP4xTP1 on `<prefill-node>` -> decode TP4/DP4 DP-attention on `<decode-node>`, a teammate's kit). n = 1
per arm unless noted.

Noise band:
- C80 stacks: >= 1.6 % (llr14 vs llr14r).
- K3 stack at C96: ±0.1-0.2 % (llr35 vs llr35r); earlier stacks ±0.9 %.
- C104: ±1 % (3 runs: 48,713 / 48,103 / 47,795, mean 48,204).

**A. 4+4 PP4 prefill -> DPA4 decode, cross-node, SGLang v0.5.22-based image (2026-10-23 .. 10-28).**
KV = `max_total_num_tokens` per decode rank; free = `available_gpu_mem` after all graph capture (DP0 log line).

| run | change (one variable) | reference | decode mem | MTP / extras | KV tokens/rank | free after capture | C | score | delta | qps | other | status | evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llr1 | teammate's kit reproduced (kit default 0.92) | — | 0.92 | K5, no custom AR, no fused kernels | 3,001,920 | 11.19 GB | 80 | 37,392 | ref | 2.557 | ISL 116.0k; TTFT p50/p90 3.54/10.14 s; TPOT 20.5 ms | reference | experiment |
| llr2 | decode mem 0.92 -> 0.95 | llr1 37,392 | 0.95 | same | 3,191,488 | 2.65 GB | 80 | 35,997 | -3.7 % | **2.619 (+2.4 %)** | ISL 109.1k (-6 %); TTFT p50/p90 3.05/6.51 s; TPOT 19.7 ms; KV xfer p50/p90 1.53/3.57 s (1.65/3.98) | neutral / ambiguous ("not a bad point", user ruling) | experiment |
| llr7r | (llr7 config, replicate with profiling) | — | 0.92 | K5 + custom AR + fused decode kernels | 2,858,496 | 10.46 GB | 80 | (llr7 41,679) | — | — | llr7 = reference for llr8/llr10 | reference | experiment |
| llr8 | decode mem 0.92 -> 0.95 | llr7 41,679 | 0.95 | K5 + AR + kernels | 3,043,456 | **2.22 GB** | 80 | — | — | — | decode aborted ~7 min into profiling: `HSA_STATUS_ERROR_OUT_OF_RESOURCES ... Available Free mem : 0 MB` | void (OOR) | experiment |
| llr10 | decode mem 0.92 -> 0.93 | llr7 41,679 | 0.93 | K5 + AR + kernels | 2,920,128 | 7.66 GB | 80 | 41,453 | -0.5 % | 2.735 (2.744) | TTFT p90 11.29 s (12.32, -8 %); TPOT 15.6 ms (15.4) | neutral; kept as base | experiment |
| llr17 | prefill chunk 8192 -> 4096 (at 0.93) | llr14 | 0.93 | K5 + AR + kernels | 2,920,128 | 7.66 GB | 80 | — | — | — | decode aborted 46 min in, OOR "Available Free mem: 0 MB", DP3 running 33 at usage 0.98 | void (OOR) | experiment |
| llr17b | chunk 4096 with decode mem back to 0.92 | llr14 | 0.92 | same | 2,858,496 | 10.46 GB | 80 | 42,225 | — | 2.791 | completed | (chunk test, not kept) | experiment |
| llr25 | decode graph cap 64 -> 80 per rank (at 0.93) | llr24 44,432 | 0.93 | K5 + AR + kernels | 2,920,128 | 5.85 GB | 96 | — | — | — | OOR 28 min into profiling | void (OOR) | experiment |
| llr27 | MTP K5 -> K3 (at 0.93) | llr24 44,432 | 0.93 | K3 | 2,920,128 | **11.74 GB** (K5 llr24: 7.66) | 96 | 46,565 | +4.8 % | 3.041 | verify-graph memory ~10.5 -> ~7.5 GB (see `mtp-depth`) | kept (MTP lever) | experiment |
| llr31 | decode graph cap 64 -> 80 per rank, at K3 (retry of llr25) | llr27 46,565 | 0.93 | K3 | 2,920,128 | 9.53 GB | 96 | 46,406 | -0.3 % | 3.041 | no OOR; per-rank running p90 18, so cap 64 never bound | neutral (not carried) | experiment |
| llr32 | (aiter GEMM retune; stack before the mem step) | — | 0.93 | K3 + draft FP8 | 2,920,512 | 11.42 GB | 96 | 47,447 | — | 3.104 | prealloc-wait 0.44; TTFT p90 14.65 s | reference | experiment |
| llr34 | draft MXFP4 instead of FP8 (at 0.93) | llr32 47,447 | 0.93 | K3 + draft MXFP4 | 2,953,664 | 13.27 GB | 96 | 47,282 | -0.3 % | 3.090 | +33,152 KV tokens and +1.85 GB free vs llr32 at the same fraction | neutral (FP8 kept) | experiment |
| **llr33** | **decode mem 0.93 -> 0.95** | llr32 47,447 | **0.95** | K3 + draft FP8 | **3,043,840 (+4.2 %)** | 5.83 GB | 96 | **47,957** | **+1.1 %** | 3.114 | prealloc-wait 0.44 -> 0.36; TTFT p90 13.28 s; TPOT 14.8 ms; step p50 42.75 ms; no HSA errors | **kept** | experiment |
| llr35 / llr35r | (GEMM csv #2; stack at 0.95) | — | 0.95 | K3 + FP8 draft | 3,043,840 | 5.80 GB | 96 | 47,843 / 47,950 | — | 3.125 / 3.126 | prealloc-wait 0.35 | reference (spread ±0.1 %) | experiment |
| llr36 | decode mem 0.95 -> 0.96 | llr35 47,843 | 0.96 | K3 + FP8 draft | 3,105,472 (+2 %) | **3.16 GB** | 96 | 47,861 | +0.04 % | 3.111 | prealloc-wait 0.35 -> 0.32; step p50 42.4 ms; no HSA errors | neutral (stay at 0.95) | experiment |
| llr37 x3 | same stack at C104 | — | 0.95 | K3 + FP8 draft | 3,043,840 | 5.80 GB | 104 | 48,713 / 48,103 / 47,795 (mean 48,204) | — | 3.19-3.21 | decode KV usage 0.92, prealloc-wait 0.58 | best stack | experiment |
| llr51 | decode mem 0.95 -> 0.96 at C104 | C104 mean 48,204 | 0.96 | K3 + FP8 draft | 3,105,472 | 3.16 GB | 104 | **48,806** (best single run) | +1.2 % | 3.208 (flat) | ISL 120.8k (base 118.8-120.5k); prealloc-wait 0.58 -> 0.51; step p50 42.2 ms; no HSA errors | open (candidate; replicate llr51r not run) | experiment |
| llr40 | decode `--enable-dp-lm-head` (at 0.95) | llr37 C104 | 0.95 | K3 + FP8 draft | 2,995,840 (-48,000) | 7.28 GB (+1.48) | 104 | 46,898 | -3.1 % | — | shows another flag moving both KV and free memory at a fixed fraction | rejected (not a fraction run) | experiment |
| llr44 -> llr45 | decode custom AR on -> off, only change (at 0.95; prefill PP comm overlap off in both) | llr44 41,457 | 0.95 | K3 + FP8 draft | 3,043,840 -> 3,191,936 (+148,096) | 5.80 -> 6.27 GB | 104 | 42,186 | +1.8 % (single run; replicate llr45r 37,919) | 2.853 -> 2.896 | custom AR cost at 0.95, measured single-variable | info (garble-free settings sweep) | experiment |

Headline: **llr33, decode mem 0.93 -> 0.95 on the K3 + FP8-draft stack, 47,447 -> 47,957 (+1.1 %) at C96**, kept. Every
later best-stack run used 0.95 (llr35, llr35r, llr37 x3, llr38, llr39, llr50, llr52), and so did the 11 runs of the
garble-free settings sweep (llr40-llr48, llr45r; some with custom AR or PP comm overlap off). No HSA error appears in
any of their decode key-line files (the only HSA hits in the 4+4 series are llr8, llr17, llr25). At C112 (llr39, 45,668, -6.3 % vs C104) decode KV usage was 0.95 and prealloc-wait 0.90: KV saturated again.

Capacity per 0.01 on this stack (computed from the log lines above):
- KV: +61,632 tokens (0.92 -> 0.93, 0.95 -> 0.96) and +61,664 (0.93 -> 0.95 over 2 steps).
- Free after capture: -2.80 GB (K5 + AR + kernels, 0.92 -> 0.93), -2.80 GB per step (K3, 0.93 -> 0.95), -2.64 GB
  (K3, 0.95 -> 0.96, llr35 5.80 -> llr36 3.16).

**B. Capacity line, decode-solo, v0.5.19-based image (2026-10-08/09).** Real 256 experts, EP1, MTP 5/1/6, same-node
P4D4 decode rank. Main cell 55,224 B/token + draft 708 B/token.

| mem | cap / rank | delta vs 0.85 | KV GB (main + draft) | avail GB after pool | outcome |
|---|---|---|---|---|---|
| 0.85 | 2,226,368 | — | 114.51 + 1.47 | 39.67 | baseline (1P1D serves) |
| 0.88 | 2,390,464 | +7.4 % | 122.95 + 1.58 | 31.19 | capacity only |
| 0.90 | 2,499,840 | +12.3 % | 128.57 + 1.65 | 25.45 | capacity only |
| 0.92 | 2,609,280 | +17.2 % | 134.20 + 1.72 | 19.75 | validated in 1P1D: 64-way burst 64/64, but token usage peaked at 0.01 |
| 0.94 | 2,718,656 | +22.1 % | 139.83 + 1.79 | 14.03 | capacity only |
| 0.95 | 2,773,376 | +24.6 % | 142.64 + 1.83 | 11.25 | capacity only on this image; see C |
| 0.96 | 2,828,032 | +27.0 % | 145.45 + 1.86 | 8.31 | capacity only |
| 0.97 | 2,882,752 | +29.5 % | 148.27 + 1.90 | 5.55 | capacity only |

Linear: +656,384 tokens from 0.85 to 0.97, **~54,700 tokens (~2.86 GB) per 0.01** (computed). "Comes up" is guaranteed by
the formula. Bring-up success says nothing about runtime safety.

**C. v0.5.21-based image, same-node 1P1D, decode 0.95 (2026-10-10/11).**
- Fused DSA indexer on: 2,762,176 tokens/rank; off: 2,773,376 (the -0.4 % follows the fused indexer on the single-variable
  pair).
- Avail ~10.9 GB.
- Full 3600 s AgentX passed at C40 and C44 several times (e.g. C40 22,114 tok/s/chip).
- Decode token usage mean was 0.32-0.39 over the 0.95 runs (0.42 in e1c, a relaxed bring-up config at 0.85, C40), so
  capacity was not binding at that concurrency (C40/C44).
- No 0.85 vs 0.95 single-variable throughput pair was run on this image (e1c is not presented as one; its other
  settings were not compared here).

**D. DCP4 decode (TP4 EP4 DP1 + decode context parallel 4), v0.5.22-based overlay.**

| run | setup | decode mem | KV (logical) | score | reference | delta | outcome |
|---|---|---|---|---|---|---|---|
| S2 / S2r | same-node P4D4, C80, 1800 s (another session) | 0.85 | 8,869,120 | 25,941 / 25,433 | — | — | completed |
| S2j / S2e,h,i,k / S2a,b | same, no patch (S2h/S2i with allocator envs, S2k TP0-only empty_cache, S2a/S2b with graph trims) | 0.87 / 0.88 / 0.92 | — | — | — | — | all aborted, HSA OOR |
| S2n | + all-rank empty_cache patch | 0.88 | 9,460,736 (+6.7 %) | 27,685 | 25,941 / 25,433 | +6.7 % / +8.9 % | completed; different node from S2/S2r |
| S2m | + patch, same node as S2n | 0.92 | 10,249,216 (+15.6 %) | 22,540 | S2n 27,685 | — | completed but slower (cause not measured) |
| dcpx12 | cross-node, C56, A1 (dcpx11 = best DCP4 run) | 0.85 -> 0.87 | 8.87 M -> 9.26 M | 24,651 | dcpx11 25,197 | -2.2 % | neutral (KV not binding at C56); 23.24 GB free after init, ran clean |
| (cross-node, no patch) | cross-node DCP4 decode | 0.90 / 0.92 | — | — | — | — | aborted, HSA OOR (pack-up lists it under "not optimizations") |

The DCP4 fraction is covered in depth by `allocator-empty-cache`. DCP4 was later dropped for DPA4 (`decode-dpa-vs-dcp`).

**E. Teammate's 3P1D, decode TP8, v0.5.21-based (2026-10-15, second-hand).**
- Setup: decode mem 0.85 -> 0.92, KV 2.99 M -> 3.36 M tokens/rank (+12.4 %).
- C176: 30,291 vs 30,562 (-0.9 %, within noise). Time with KV > 90 % fell 37.7 % -> 15.3 % and prealloc waits 0.52 -> 0.08,
  but output fell 232.5 -> 228.2 tok/s/GPU. The teammate reads C176 as bound by decode step compute.
- C192 at 0.92: 31,829 (+4.1 % vs the warm C176 30,562; single run, warm-up confounded). KV > 90 % time was back at 45.9 %.
- Teammate's reading: the extra KV paid off only by enabling the higher concurrency point.

## Environment

- Hardware: 8 x AMD Instinct MI355X (gfx950, 287.98 GiB) per node. 4+4 set: `<prefill-node>` GPU4-7 -> `<decode-node>`
  GPU4-7, Mooncake over 8 RDMA rails.
- 4+4 set software: `${IMAGE}` (SGLang v0.5.22-based ROCm image + local patches; sglang `0.5.22.dev20261018+g8dee3f6bdb`,
  built from the Infera `deploy/docker/Dockerfile.sglang` recipe). The teammate's PD kit adds:
  - `index_share_for_mtp_iteration` on both legs;
  - decode overlay with fused sparse-MLA / indexer / MoE kernels from a kernel team;
  - decode custom all-reduce on from llr7;
  - two aiter BF16 GEMM tuned csvs from llr32/llr35.
- Bench: InferenceX AgentX `918524ff94`, 3600 s.
- Capacity-line set: SGLang v0.5.19-based image (`0.5.19.dev20260917+ga9fb1c3238`), same-node decode-solo.
- v0.5.21 set: SGLang v0.5.21-based image, sglang `11b1fb21de`.
- DCP set: v0.5.22-based image + sglang overlay (`ab7a898b77` same-node, `93034eba91` cross-node).
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`), KV fp8_e4m3, page 64, EAGLE MTP.
- Full placeholder environment: `items/env/environment.md`.

## Watch out

- **Linear capacity, non-linear risk.** Capacity per 0.01 is constant (~54,700 tokens on v0.5.19; ~61,600 on the 4+4
  v0.5.22 stack). Runtime safety falls off a cliff, and when depends on the rest of the stack.
- **Free-after-capture alone did not predict the abort.** Survived: 2.65 GB (llr2, K5 without AR/kernels, full run) and
  3.16 GB (K3 at 0.96, 2 runs). Aborted: 2.22 GB (llr8), 5.85 GB (llr25, graph cap 80) and 7.66 GB (llr17, prefill chunk
  4096 let one decode rank admit 33 running at usage 0.98). Treat free-after-capture as necessary, not sufficient.
  Mechanism not established. See `hsa-oor-headroom`. Second-hand hint only: another session saw the torch reserve rise
  ~1.4 GiB/rank above live tensors on a same-node DPA4 decode at 0.92; the 4+4 pack-up then called anything above 0.92
  dependent on an empty_cache port that was never run on DPA4.
- **"Survived N runs" is not "safe".** 0.93 ran llr10-llr16 cleanly (the pack-up notes count five clean runs). It aborted
  in llr17 when a neighbouring change raised peak admission. The pack-up then called 0.92 "the robust value". The stack
  nevertheless stayed at 0.93 from llr18 to llr32: llr19-llr24 and llr26-llr32 completed, llr25 aborted (graph cap 80).
  Keep a per-run guard (a stability safeguard, not paperwork).
- **A failed value can become valid later.** 0.95 aborted at K5 + AR + kernels (llr8) and ran cleanly in 10 best-stack
  runs at K3 (plus 11 garble-free-sweep runs). The same holds for graph cap 80: OOR at K5 (llr25, 5.85 GB) but clean at
  K3 (llr31, 9.53 GB).
  The edge `enabled-by -> mtp-depth` is measured: K3 left ~4.1 GB more free after capture at 0.93 (11.74 vs 7.66 GB).
  The edge `enabled-by -> draft-quantization` is weaker. The FP8 draft (online quantization) did not change the free
  memory at the startup line: 11.73 GB (llr29, K3 + FP8 draft) vs 11.74 GB (llr27, K3), and at K5 7.65 GB (llr26, FP8
  draft) vs 7.66 GB (llr24). Its contribution to the 0.95 headroom is not shown by these logs. An MXFP4 draft did free
  memory (llr34: 13.27 vs 11.42 GB, +33,152 KV tokens at 0.93) but was not kept (neutral score, lower real acceptance
  reported in its pack-up).
- **Mix drift.** llr2 scored -3.7 % while qps rose 2.4 % and TTFT p90 fell 36 %. Mean ISL was 6 % shorter, and the score
  is input-token weighted. Report qps, ISL and latency with the score (`judge-beyond-score`).
- **Neutral at one concurrency, positive at another.** 0.96 was +0.04 % at C96 and +1.2 % at C104 (single run, qps flat,
  ISL +1.5 %: possibly the mix). Do not keep it without the replicate.
- **More KV can make it slower.** S2m (DCP4 0.92 + patch) was 18.6 % below S2n (0.88 + patch) on the same node, cause not
  measured. On the teammate's 3P1D, extra KV at a compute-bound concurrency lowered output.
- **Other knobs eat the same headroom.** At 0.92, the llr7 additions (decode custom AR, fused-kernel overlay,
  `SGLANG_OPT_USE_TOPK_V2=false`) took 143,424 tokens/rank and 0.73 GB of free-after-capture (llr1 vs llr7r, computed;
  split between them not measured; index_share alone changed nothing: llr3 3,001,920 / 11.20 GB). Custom AR alone was
  later measured single-variable at 0.95 on the K3 stack: turning it off gave +148,096 tokens/rank and +0.47 GB free
  (llr44 -> llr45). `--enable-dp-lm-head` cost 48,000 tokens/rank at 0.95 while leaving 1.48 GB more free (llr40). A
  larger per-rank graph cap did not change KV but aborted at K5.
- **Simulated acceptance.** All throughput numbers use forced acceptance. They say nothing about correctness, and real
  acceptance changes the batch and memory profile.
- **Single runs.** Every arm is n = 1 except the stack replicates named above.
- **Desensitized labels.** Run ids (llrN, S2x, dcpxN) are internal labels kept for traceability.

## Open directions
GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this node:
- Not run: 0.96 replicate llr51r (+1.2 % single, qps flat, ISL +1.5 %); the empty_cache patch on DPA4 (ported only);
  anything above 0.96 on DPA4; a 0.85 vs 0.95 single-variable pair on v0.5.21; the user's "kernel path needing memory
  headroom" hint (llr2). Not measured: what eats headroom before the DPA4 aborts (7.66 GB aborted, 2.65 GB survived),
  why DCP4 0.92 + patch was slower than 0.88, the split of the llr7 143,424-token cost (custom AR / kernels / TOPK_V2).
Where it could flip (inference): a smaller KV cell or more HBM, where decode KV does not bind at the scoring
concurrency (neutral, as at C40/C44/C56); a compute-bound decode step (teammate's C176); a stack with less graph and
runtime memory (no MTP, K3, no custom AR), where higher fractions stay safe.
If this lever stalls (KV binds again at the next concurrency, as at C112, or headroom is gone): re-diagnose with
`bottleneck-localization`, then weigh structural options: decode layout (`decode-dpa-vs-dcp`), P:D ratio / instance
count (`shape-pd-ratio-instances`, `deployment-shape`), decode prefix reuse (`context-resend-decode-radix`), graph
memory via `mtp-depth`, or the blocked items in `decode-capacity-closed-doors` (decode HiCache, DSA index-K elision).
Cheap analysis before a GPU run on a new model:
- Code (LSP/serena): the budget `rest = avail - pre*(1 - mfs)` in `mem_cache/kv_cache_configurator.py`;
  `post_capture_kv_sizing_planned` (False for MLA). Both GLM-5.2 reads are second-hand; re-check on the new tree.
- Upstream: precedent sglang issue #46831 (allocator reserve growth, `allocator-empty-cache`); `gh search issues/prs`
  in sglang for mem-fraction-static with MTP / CUDA graph, HIP out of resources, post-capture KV resize.
- Logs: startup `max_total_num_tokens=` / `available_gpu_mem=`, `Capture ... mem usage=`, per-rank `Decode batch`
  token usage and `#prealloc-req`, decode step p50, VRAM sampled over a full run.
- Decisive vs unnecessary: usage ~0.9+, high prealloc-wait and several GB free after capture make one guarded step
  worth running; low usage or prealloc-wait ~0 makes it unnecessary.

## Mechanism (evidenced)

- **Experiment.** The pool is a formula of the fraction. Capacity is exactly linear (table B; the v0.5.22 per-step deltas
  in table A).
- **Experiment.** Changing the CUDA-graph max bs (64 -> 16) moved capacity by exactly 0, twice. The pool is sized before
  graph capture, so graph changes only move runtime headroom.
- **Code read (recorded by another session's DCP report on sglang `ab7a898b77`; not re-checked here).** The static
  budget is `rest = avail - pre*(1 - mfs)` in `mem_cache/kv_cache_configurator.py`.
- **Code read (recorded in the capacity report as a ledger code read; not re-checked here).** A post-capture resize that
  could reclaim slack (`post_capture_kv_sizing_planned`) returns False for MLA models.
- **Experiment, DCP4 decode.** The caching allocator's reserve grew +15.7 GiB while live tensors grew +0.8 GiB, until the
  device was full (16.36 -> 0.92 GiB free) and the HIP runtime aborted with OUT_OF_RESOURCES 2 s later. The link from
  "device full" to OOR is inferred from timing; one run (S2f, expandable segments) aborted with 2.9 GiB still free 3 s
  before, so that link is not complete. Whether the DPA4 aborts have the same cause is not measured.
- **Not established:**
  - why the abort threshold differs between stacks (7.66 GB aborted, 2.65 GB survived);
  - why DCP4 0.92 + patch was slower than 0.88 + patch.

## Sub-items

### Capacity line (decode-solo sweep)
- **What was run.** Table B. Measure decode-solo: a solo control at 0.85 reproduced the 1P1D value exactly, and 1P1D at
  0.92 reproduced the solo 2,609,280 exactly.
- **Use.** Use it to predict tokens per step and the post-pool free memory for a new model. Then validate the top point
  under load.

### v0.5.21 validation of 0.95
- **What was measured.** Table C: 0.95 ran full AgentX at C40/C44. Token usage stayed ~0.32-0.42, so capacity was not
  tested as a binding limit there.
- **Fused-indexer cost.** It costs ~0.4 % of capacity (2,773,376 -> 2,762,176).

### 4+4 stack ladder (0.92 -> 0.93 -> 0.95 -> 0.96)
- **Data.** Table A.
- **Order of events.**
  1. Kit default 0.92.
  2. 0.95 ambiguous without AR/kernels (llr2).
  3. 0.95 OOR with them (llr8).
  4. 0.93 neutral and kept (llr10), with an abort under a heavier admission (llr17).
  5. K3 freed graph memory (llr27).
  6. 0.95 +1.1 % kept (llr33).
  7. 0.96 neutral at C96 (llr36), +1.2 % unreplicated at C104 (llr51).
- **Next planned step at machine release.** llr51r (keep if >= +1 % again).

### Free-after-capture vs outcome
| free after capture | stack | outcome |
|---|---|---|
| 11.19-11.74 GB | 0.92 kit / K3 0.93 | clean |
| 10.46 GB | K5 + AR + kernels, 0.92 | clean |
| 7.66 GB | K5 + AR + kernels, 0.93 | clean in llr10-16 and llr19-24, **aborted** in llr17 (chunk 4096) |
| 13.27 GB | K3 0.93, MXFP4 draft | clean (llr34) |
| 9.53 GB | K3 0.93 + graph cap 80 | clean (llr31) |
| 7.28 GB | K3 0.95 + dp-lm-head | clean (llr40) |
| 6.27 GB | K3 0.95, custom AR off | clean (llr45-llr48, 5 runs) |
| 5.85 GB | K5 0.93 + graph cap 80 | **aborted** (llr25) |
| 5.79-5.83 GB | K3 0.95 | clean (10 best-stack runs + llr41-llr44) |
| 3.16 GB | K3 0.96 | clean (2 runs) |
| 2.65 GB | K5 0.95, no AR/kernels | clean (1 run) |
| 2.22 GB | K5 0.95 + AR + kernels | **aborted** (llr8) |

### DCP4 decode fractions
- **Data.** Table D.
- **Without the empty_cache patch.** Same-node DCP4 aborted at 0.87 and above. Cross-node dcpx12 at 0.87 completed but
  gained nothing at C56; cross-node 0.90 / 0.92 aborted.
- **With the patch.** 0.88 was the best DCP4 point.
- **More.** Details, patch and allocator-env negatives: `allocator-empty-cache`.

### Teammate's 3P1D (second-hand)
- **Data.** Table E.
- **Lesson.** Extra decode KV at fixed concurrency does nothing when the step is compute-bound. It pays by allowing a
  higher concurrency point.

### Mix-drift trap (llr2)
- **Data.** Table A, llr2.
- **User ruling (2026-10-24).** 0.95 is "not a bad point". Re-use it when the decode is KV-capacity bound. It may also
  matter for a kernel path that needs memory headroom to take its fast path (not checked).

### Stage-file campaign layout
- **Layout.** The DCP4 GMU campaign encoded every variant as a small stage file over one base (S2.env):
  - S2a 0.92 + no draft-extend graph;
  - S2b + graph max bs 64;
  - S2c 0.90;
  - S2d/S2e 0.88;
  - S2f/S2h allocator expandable segments;
  - S2i GC threshold;
  - S2j 0.87;
  - S2k TP0-only empty_cache;
  - S2l S2k at 0.92;
  - S2m/S2n all-rank empty_cache at 0.92/0.88;
  - S2o S2m with SDMA off on another node class;
  - S2r S2 unchanged with VRAM sampling.
- **Why.** This keeps "one variable per round" auditable by diff. The 4+4 series did the same with one `llrN.site.env` per
  run (only `DECODE_EXTRA_ARGS` differs for a fraction step).

## Sources

- pack-up v0521-cap-c44c48 (2026-10-13), analysis/decode.kvcache.report §2.2 round table, §3 key conclusions.
- pack-up 1p1d-v0521-agentx-c44 (2026-10-12): environment, working_process R001, results/analysis/decode_stats.
- pack-up llrepro-pp4-dpa4 (2026-10-24): README results, notes §1, scripts/llr1-llr2 site files, results/llr decode
  key lines.
- pack-up llrepro-kf-ar-topk (2026-10-24): README results + addendum (llr8), results/llr/llr8 key lines and abort excerpt.
- pack-up llrepro-atomdyn-tune (2026-10-25): README results, notes §3, scripts/llr10, llr17, llr17b site files, results/llr
  key lines.
- pack-up llrepro-ppcomm-c88 (2026-10-25): README results, site files llr17b-llr23, key lines.
- pack-up llrepro-c96-bottleneck and llrepro-k3-mtp (2026-10-26): README, key lines llr24-llr28.
- pack-up llrepro-k3-fp8-gemm-mem (2026-10-27): README, notes, results/llr/summary and key lines llr29-llr36.
- pack-up llrepro-c104-conc (2026-10-27) and llrepro-c104-tail (2026-10-28): README, results/llr/llr51 bneck,
  sites/llr51.
- pack-up llrepro-garblefree-sweep (2026-10-28): README, sites llr37r/llr44/llr45, results/llr/llr40-llr48 key lines.
- optimization ledger (2026-10-28): entries A-4, A-8, A-10, A-25, A-33, A-36, A-51, A-51r, section F.
- pack-up dcpx-pack-fix-best (2026-10-23), opt.readme §5-§6 and "not optimizations".
- pack-up dcp4-decode-gmu (2026-10-23, another session): README, OPTIMIZATION §1-§5, scripts/stages.
- teammate's 3P1D TP4/TP8 v0.5.21 result notes (2026-10-15) §3.1 items 9-10, §4.8.
- weekly report 2026-10-19..10-26 (main results); project status notes 2026-10-24 .. 10-28.
