# TP8 DP-attention decode sweep: EP8 vs EP1 at C=48..320, and its link to the C=256 kernel profiles

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `sweep-tp8-ep8-vs-ep1` from the original `kernel_profiling` task package (draft, historical).

## Purpose

A concurrency sweep with the in-process (scheduler-free) decode bench that answers one layout
question for a MoE + DSA/MLA + MTP model on one 8-GPU node: **with TP8 and DP-attention on, does
expert parallelism (EP8) or plain TP MoE (EP1) give the lower decode TPOT, and does the answer hold
from low to high concurrency?** It also shows how a sweep is tied to a kernel profile at one of its
points (C=256), so that a TPOT gap can be followed down to the kernel rows that move.

Transferability: the method is **[agnostic]** (same-node, same-container, back-to-back single-variable
sweep; deterministic validity gate; capacity arithmetic; sweep-to-profile link). The numbers are
**[arch:MoE MXFP4 + DSA + EAGLE/MTP]** priors for GLM-5.2-MXFP4 on 8x MI355X, not rules.

Takeaway for a new model: on GLM-5.2 at TP8/DPA, EP1 was faster than EP8 at 9 of 10 concurrencies,
by -12.62 % TPOT at C=48 shrinking to -1.17 % at C=320 (C=224: +0.19 %). Every point is a single
run, so differences of a few percent are inside unmeasured run-to-run variation. Treat "EP on" as a
lever to measure per model and per concurrency, not as a default; and keep curves of different TP
sizes as separate curves.

What the bench is (see handoff:tool-inprocess-step-bench): `bench/profile_decode.py` drives SGLang's
`TpModelWorker` + `EAGLEWorkerV2` directly (no HTTP server, no Scheduler, no PD path). Real target
and draft weights, real MoE routing, real kernels; synthetic FP8 prefix KV and **simulated
acceptance** (accept length 3.61). It measures the decode loop, not serving and not correctness.

## How to run

Full command sketch: `items/command`. Procedure (what ran on GLM-5.2, generalized):

1. **Cheap analysis first (no GPU).**
   - Resolve the request-slot cap CPU-only: with speculative decoding the pinned SGLang resets
     `max_running_requests` to 48 ("Max running requests is reset to 48 for speculative decoding"),
     and `kv_cache_configurator.py:1880-1883` sizes the per-rank `ReqToTokenPool` as
     `max_running_requests // attn_dp_size` (48 // 8 = 6 slots at DP8). Any local batch above 6
     fails at `alloc_req_slots` with a message that reads like memory. Pass
     `--max-running-requests C` (global; SGLang divides by the attention-DP size).
   - Capacity arithmetic: per-request reservation (here 80,064 tokens = ISL 70000 + OSL 10000 +
     speculative reserve 12 = 80,012, rounded up to page 64) x local batch must fit the per-rank KV pool (here 3,448,128 EP8 /
     3,471,936 EP1). That bounds the top of the sweep before any run (C=320 needs 3,202,560 = 92.9 %
     of the EP8 pool; C=352 would need 3,522,816 and exceed both).
   - Read the MoE dispatch path for `--ep-size N` with `--moe-a2a-backend none` (serena/LSP: the
     fused-MoE layer's EP branch and the collective it issues) to predict which collectives change.
     On GLM-5.2 this read was not done before the sweep; the profiles below show what changed.
   - Search upstream sglang issues/PRs for "ep-size 1 vs ep dp-attention decode" and for the MoE
     kernel family your model uses; a known regression or a2a backend change can make the run
     unnecessary.
2. **Build one container and keep it.** Pin the image by digest, carry the image's tuned GEMM CSVs
   byte-for-byte if you relocate `/tmp/aiter_configs`, warm the AITER JIT cache with one discarded
   point at the heaviest config.
3. **Arm A sweep (EP8)**, then **arm B sweep (EP1)** in the same container, back to back, every other
   flag byte-identical: `run_tp8_ep8_dpa.sh 48 64 96 128 160 192 224 256 288 320`, then
   `run_tp8_noep_dpa.sh <same list>`. Each point goes through a per-point launcher that refuses an
   existing output dir (sweep is resumable), snapshots code hashes, and records the exit code.
   (Better, see Open directions: interleave arms per C, ABBA, instead of two blocks.)
4. **Gate every point** with the collector (exit non-zero on any problem): `complete == true`,
   `useful_output_tokens == C x 10000`, `verify_iterations == 2768`,
   `realized_accept_length == 3.6134393063583814` bit-exact, topology `(tp, dp, dpa) == (8, 8, true)`
   with `ep` as requested, `local_batch_size == C/8`, `moe_a2a_backend == none`, driver exit 0.
5. **Read** `tpot_ms` per C per arm; delta = (EP1 - EP8) / EP8. Do not count tok/s as a second
   result: the harness defines `tok/s = C x 1000 / TPOT`.
6. **Link to a profile at one point** (here C=256): profile both arms at the same point with the
   bench's opt-in torch.profiler window (graph ON, full OSL, window at the mean context, rank 0,
   `top_by_self_device_time_device_kernels_only`), then diff the kernel rows (section "C=256
   profiling link"). See handoff:profile-ep8-c256-decode and handoff:profile-pr51-50-54-c256.
7. **Decision rule (guidance).** Keep the faster layout at the concurrency you will serve, if the gap
   exceeds the measured noise floor (here ~0.2 % within a node, up to ~1 % between nodes, from the
   TP4 sweeps; within-run upward drift +0.47 to +0.66 % first-vs-last quartile, +0.35 to +0.61 %
   thirds split, measured in a later TP8/EP1 C=256 session on another node). Below that, repeat
   with ABBA interleaving before choosing.

## Result

GLM-5.2-MXFP4, 8x MI355X, one node, one container, 2026-09-14. Fixed: TP8, DP8, DPA on,
`--moe-a2a-backend none`, ISL 70000, OSL 10000, EAGLE steps 5 / draft 6 / topk 1, accept 3.61
(simulated), FP8 KV, `--mem-fraction-static 0.85`, `--max-running-requests C`, warmup 10. Only
variable: `--ep-size 8` vs `--ep-size 1`. All 20 points passed the gate; `verify_iterations` 2768 and
`realized_accept_length` 3.6134393063583814 identical at all 20. Single runs, no repeats.
Evidence class: experiment.

### Sweep table (TPOT ms; delta = (EP1 - EP8) / EP8; negative = EP1 faster)

| C | local batch | EP8 TPOT | EP1 TPOT | delta | delta ms | EP8 tok/s | EP1 tok/s | EP8 tok/s/GPU | EP1 tok/s/GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 | 6 | 12.083191 | 10.558471 | **-12.62 %** | -1.525 | 3972.46 | 4546.11 | 496.56 | 568.26 |
| 64 | 8 | 13.142842 | 11.974589 | -8.89 % | -1.168 | 4869.57 | 5344.65 | 608.70 | 668.08 |
| 96 | 12 | 16.237883 | 14.912221 | -8.16 % | -1.326 | 5912.10 | 6437.67 | 739.01 | 804.71 |
| 128 | 16 | 17.847757 | 17.323120 | -2.94 % | -0.525 | 7171.77 | 7388.97 | 896.47 | 923.62 |
| 160 | 20 | 20.842523 | 19.727784 | -5.35 % | -1.115 | 7676.61 | 8110.39 | 959.58 | 1013.80 |
| 192 | 24 | 22.725100 | 21.995037 | -3.21 % | -0.730 | 8448.81 | 8729.24 | 1056.10 | 1091.16 |
| 224 | 28 | 24.215758 | 24.262255 | **+0.19 %** | +0.046 | 9250.17 | 9232.45 | 1156.27 | 1154.06 |
| 256 | 32 | 26.251939 | 25.674006 | -2.20 % | -0.578 | 9751.66 | 9971.17 | 1218.96 | 1246.40 |
| 288 | 36 | 28.918122 | 28.373166 | -1.88 % | -0.545 | 9959.15 | 10150.44 | 1244.89 | 1268.80 |
| 320 | 40 | 30.771935 | 30.410779 | -1.17 % | -0.361 | 10399.09 | 10522.58 | 1299.89 | 1315.32 |

Full precision and per-point extras (decode seconds, load/capture seconds, reserved tokens, peak
allocated bytes): `items/result/ep8_vs_ep1_sweep.csv`. "delta ms" and per-iteration times below are
arithmetic on the CSV, not separate measurements.

Shape of the curves (arithmetic): from C=48 to C=320, EP8 TPOT x2.55 for tok/s x2.62; EP1 TPOT x2.88
for tok/s x2.31. The EP1 advantage in absolute ms shrinks from -1.53 ms (C48) to -0.36 ms (C320) and
is non-monotone in between (C128 -0.53, C160 -1.12). No per-stage attribution was done for the
sweep, so no mechanism for the shape is claimed.

### Capacity and memory (measured, both arms)

| quantity | EP8 | EP1 | note |
|---|---:|---:|---|
| KV pool per rank (`#tokens`) | 3,448,128 | 3,471,936 | EP1 +0.69 %, stable at every point; **unexplained** |
| `target_initialized_bytes` | 164.48 GB | 165.61 GB | EP1 larger, so "EP1 weights are cheaper" does not explain the pool |
| reserved tokens per request | 80,064 | 80,064 | page 64, speculative reserve 12 |
| C=320 reservation | 3,202,560 (92.9 % of pool) | 3,202,560 | passed |
| C=352 would need | 3,522,816 | 3,522,816 | exceeds both pools: next failure is reservation, not device memory |
| `max_memory_allocated_bytes` C48 -> C320 | 253.45 -> 256.36 GB | 253.36 -> 256.26 GB | 288 GB cards; the EP1 span is in the CSV, the packup report only discussed EP8 |

### C=256 profiling link

The C=256 point was profiled for both layouts, in two different sessions. Instrument: the bench's
opt-in profiling module (torch.profiler window, graph ON, full OSL, iterations 1384-1394 at mean
context ~75000, rank 0; SGLang DeviceTimer for phase shares over the whole loop). A profiled run is
**not** a performance measurement (`is_performance_measurement: false`).

| | EP8 profile | EP1 profile |
|---|---|---|
| node / date | same node as the sweep, 2026-09-14 (pack-up dated 09-15) | **a different node**, 2026-09-15 |
| image / stack | sweep image (SGLang 402df1e1, AITER 2c71811b) | a newer image built for an SGLang PR evaluation, with PR #51 enabled (`SGLANG_GLM_NEXTN_MOE_PTPC=1`, draft MoE in per-channel FP8) |
| profiled TPOT (not a perf number) | 26.3154 ms (sweep 26.2519, +0.24 %) | 25.4977 ms |
| unprofiled bench TPOT at C=256 on that stack | 26.2519 (sweep) | 25.5004 mean of 3 (PTPC=1 arm), 25.7468 mean of 3 (PTPC=0 arm), sweep EP1 25.6740 |
| device-kernel total, 10 iters | 887.79 ms | 883.282 ms |
| phases `target_verify` / `eagle_draft` / `eagle_draft_extend` | 90.1 / 6.0 / 4.0 % | 91.16 / 4.95 / 3.90 % |
| wall per iteration | 95.070 ms profiled; 94.84 ms from sweep decode seconds / 2768 | 92.75 ms from sweep decode seconds / 2768 (sweep run) |

So the EP8-vs-EP1 profile pair is **not** a single-variable pair (node, image and the draft-MoE
quantization differ). Read the diff below as a pointer to which rows move, not as attribution.

Top kernels (ms over the 10-iteration window, share of device-kernel total):

| kernel (role) | EP8 ms (%) | EP1 ms (%) | calls EP8 / EP1 |
|---|---:|---:|---|
| `main_kernel` (TileLang DSA sparse MLA, partial + combine) | 216.96 (24.4) | 222.432 (25.18) | 1580 / 1580 |
| `ncclDevKernel_Generic_1` (collective) | 113.74 (12.8) | absent | 791 / 0 |
| `aiter::cross_device_reduce_2stage<bf16,8>` (all-reduce) | 75.45 (8.5) | 146.945 (16.64) | 810 / 1600 |
| `aiter::allgather_vec<bf16,8>` | 20.56 (2.3) | 20.546 (2.33) | 20 / 20 |
| MoE stage 1 `mfma_moe1_silu_mul_afp4_wfp4_*` | 75.58 (8.5) | 72.208 (8.17) | 750 / 750 (different variant) |
| MoE stage 2 | `mfma_moe2_afp4_wfp4_bf16_cshuffle` 50.32 (5.7) | `gemm2_a4w4_port_..._persist_cu256` 62.057 (7.03) | 750 / 750 |
| `moe_reduction_kernel_0` | not in EP8 top 10 | 20.847 (2.36) | - / 750 |
| `_gluon_deepgemm_fp8_paged_mqa_logits_preshuffle` (DSA indexer logits) | 58.75 (6.6) | 57.867 (6.55) | 220 / 220 |
| `hgemm_bf16_128x192x64x3_SPK4` (dense GEMM) | 52.24 (5.9) | 52.440 (5.94) | 790 / 790 |
| `_fused_fp8_bmm_rope_cat_and_cache_mla` | 35.21 (4.0) | 37.721 (4.27) | 780 / 780 |
| `hgemm_bf16_128x128x64x5_SPK1` | 18.92 (2.1) | 20.502 (2.32) | 790 / 790 |

Category sums over the listed rows (arithmetic): collectives EP8 209.75 ms (23.6 %) vs EP1 167.49 ms
(19.0 %); MoE rows EP8 125.90 ms vs EP1 155.11 ms. The visible pattern is "EP1 drops the
`ncclDevKernel_Generic_1` collective, doubles the call count of the aiter all-reduce, and runs a
different, larger MoE kernel set". The two reports label `ncclDevKernel_Generic_1` differently (TP
all-reduce vs expert traffic); which collective it is was not settled by a code read. The 10-iteration
device-kernel totals differ by only -0.51 % while the sweep TPOT differs by -2.20 %: the per-arm
budget does not close from these two windows, and the profile pair cannot explain the sweep delta.

What the EP8 profile alone established (handoff:profile-ep8-c256-decode): GPU-bound (DeviceTimer GPU
92.856 of 95.070 ms/iter = 97.7 %); attention 31.0 % > communication 23.6 % > MoE 14.2 % > dense
GEMM 8.0 %; CUDA graph OFF costs +42.3 % wall with kernel time -2.4 % (launch overhead, 205 vs 5392
host runtime calls per iteration).

### Run summary

| label | value | reference | delta | date | status | evidence |
|---|---|---|---|---|---|---|
| EP1 vs EP8, C=48 | 10.558471 ms | 12.083191 ms | -12.62 % | 2026-09-14 | open (single run) | experiment |
| EP1 vs EP8, C=128 | 17.323120 ms | 17.847757 ms | -2.94 % | 2026-09-14 | open (single run) | experiment |
| EP1 vs EP8, C=224 | 24.262255 ms | 24.215758 ms | +0.19 % | 2026-09-14 | open (sign flip) | experiment |
| EP1 vs EP8, C=256 | 25.674006 ms | 26.251939 ms | -2.20 % | 2026-09-14 | open (single run) | experiment |
| EP1 vs EP8, C=320 | 30.410779 ms | 30.771935 ms | -1.17 % | 2026-09-14 | open (single run) | experiment |
| C=256 profile pair | 883.282 ms kernels | 887.79 ms | -0.51 % | 2026-09-14 / 09-15 | info (not single-variable) | experiment |

Cost: 3107 s compute for the ten EP8 points and 3055 s for the ten EP1 points (sum of
`launch_wall_seconds`, 214 s at C=48 to 384 s at C=320), plus a slow cold first point. Five failed
bring-up attempts preceded the sweep (four container/permission problems, one request-slot cap);
none changed a benchmark parameter.

## Environment

Placeholder form; details in `items/env/environment.md`.

- One node, 8x AMD Instinct MI355X (gfx950, 288 GB each), all 8 GPUs used, single node (no RDMA in
  the result). 2x EPYC 9575F, 3 TiB RAM.
- `${IMAGE}`: ROCm 7.2 image with SGLang `402df1e1e453e1e85ec0f5ac4052d36598cc691a`, AITER
  `2c71811b32c8ce2e1266aedaec199df7d90f597d` (read from `git -C /aiter rev-parse HEAD`; the image's
  `AITER_COMMIT` env var carries a different commit, not investigated), torch `2.9.1+rocm7.2.0`, triton `3.7.0`,
  FlyDSL `0.3.2`. Pinned by digest.
- `${MODEL_DIR}`: GLM-5.2-MXFP4 (78 layers + 1 NextN layer, ~408 GB), read-only.
- Bench: the in-process decode bench (`sglang_decode_internal_bench_and_profiling/bench/`), unmodified
  for the sweep (empty working-tree diff, hashes identical across all 20 points); the profiling
  window needs the commit that added the opt-in profiling module (`23f472d2`).
- Env that affects the result (set in the container): `AITER_USE_FLYDSL_MOE_SORTING=1`,
  `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1`, `SGLANG_OPT_USE_TOPK_V2=false`, `HF_HUB_OFFLINE=1`;
  image defaults kept (`SGLANG_USE_AITER=1`, `SGLANG_MOE_PADDING=1`, `NCCL_MIN_NCHANNELS=112`,
  `ROCM_QUICK_REDUCE_QUANTIZATION=INT8`, `HIP_FORCE_DEV_KERNARG=1`, ...).

## Watch out

- **Single runs.** No point was repeated. Noise references measured elsewhere: TP4 same-node
  near-repeats ~0.2 %; TP4 node-to-node spread up to ~1 %; within-run upward drift +0.47 to +0.66 %
  (first vs last quartile; +0.35 to +0.61 % with a thirds split) in a later TP8/EP1 C=256 session on
  another node. The C=224 sign flip (+0.19 %) is inside that band. The C=128 (-2.94 %) vs C=160
  (-5.35 %) non-monotonicity is a 2.4-point swing, larger than any of those figures: it is
  unexplained, not shown to be noise, and needs repeats.
- **Two blocks, not interleaved.** The EP8 block ran first, then EP1. Drift collinear with arm order
  was not controlled; ABBA per C would.
- **Requested != ran.** `--dsa-decode-backend flydsl` was requested; FlyDSL sparse MLA declines 64
  local Q heads under DPA, and TileLang (`main_kernel`) ran. Assert kernel identity from logs and the
  kernel histogram, not from the flag.
- **`--max-running-requests C` is mandatory above C=48** with speculative decoding (6 slots per rank
  at DP8 otherwise); it is a slot-table fix, not a tuning knob.
- **Simulated acceptance.** `complete: true` and the fixed accept length prove the same logical work
  ran, not that outputs are correct.
- **Profile pair is not single-variable** (node, image, PR #51 PTPC draft MoE). A profiled TPOT is
  never a performance number; the parenthesised profiled TPOTs must not be compared with bench rows.
- **Tuned GEMM CSVs are part of the configuration.** When `/tmp/aiter_configs` is root-owned in the
  image and the container runs non-root, copy the CSVs byte-for-byte to a writable mount; an empty
  dir silently changes GEMM kernel selection.
- **Non-root container on a root_squash share**: also synthesize passwd/group for an LDAP-only uid,
  and drop `/root/.cargo/bin` from PATH (inductor's `nvcc` probe turns EACCES into PermissionError
  during graph capture).
- **Graph capture is slow and silent** (~5 min at C=128); a cold first point takes far longer. Never
  `tail`/`cat` the runtime log without a byte limit (multi-MB single-line tqdm bars).
- Do not splice this TP8 curve with TP4 curves (different TP, different node, different C grid).

More in `items/watchout`.

## Open directions

- **Not isolated:** where the EP1 advantage comes from and why it shrinks overall (non-monotonically) with C. Cheapest decisive
  step: a **same-node, same-image** EP8/EP1 profile pair at two points (C=48, where the gap is
  -12.6 %, and C=256), graph ON, same window; diff collectives vs MoE rows per iteration. If the
  collective delta per iteration does not cover the TPOT delta, look at the non-kernel time
  (DeviceTimer minus kernel sum) next.
- **Not repeated:** C=224 sign flip and C=128/C=160 non-monotonicity. Repeat C=128, 160, 224 with
  ABBA interleaving (n=3 per arm) before believing the curve shape.
- **Not explained:** EP1 KV pool +0.69 % with larger `target_initialized_bytes`. A staged memory
  read (after load, after capture, at pool sizing) settles it; cheap, one run per arm.
- **Not tried:** an all-to-all MoE backend (`--moe-a2a-backend` other than `none`, e.g. a DeepEP /
  MoRI-style dispatch where the image supports it) for EP8; EP2/EP4 at TP8; DPA off at TP8; C>320
  (needs a smaller reservation: shorter ISL/OSL or a larger mem fraction).
- **Possible flip conditions for a new model (untested hypotheses, not findings):** a different
  expert count / top-k / expert FFN size; larger local batches per rank; an a2a backend that
  overlaps dispatch with compute; a different all-reduce implementation or size threshold (EP1
  doubled the aiter all-reduce call count here). None of these was varied on GLM-5.2; any of them
  may change the sign, so re-measure at the serving concurrency.
- **Structural alternative if layout stops paying:** the profile says attention (DSA sparse MLA +
  indexer logits, ~31 %) is the largest category at C=256, not communication; kernel work there
  (handoff:kf-campaign-sparse-mla, pdx:kf-decode-overlay) or MoE GEMM retune (pdx:aiter-gemm-retune)
  may be the bigger lever.
- **Cheap analysis before any GPU run** (paths from an upstream SGLang checkout of 2026-07; re-locate
  them at your pinned commit with serena/LSP `find_symbol` / `find_referencing_symbols`):
  - `python/sglang/srt/layers/moe/fused_moe_triton/layer.py`: `moe_ep_size` sets the local expert
    count (`_num_local_routed = _num_global_routed // moe_ep_size`), and the layer issues
    `tensor_model_parallel_all_reduce` when `reduce_results and (moe_tp_size > 1 or moe_ep_size > 1)`.
    Trace which group that all-reduce runs on under DP-attention for EP8 vs EP1, and what tensor size
    it sees.
  - `python/sglang/srt/layers/moe/token_dispatcher/standard.py` (the dispatcher used with
    `--moe-a2a-backend none`) vs `deepep.py` / `moriep.py` / `mooncake.py` (a2a alternatives).
  - `python/sglang/srt/distributed/parallel_state.py` and
    `python/sglang/srt/distributed/device_communicators/custom_all_reduce.py` (+ `quick_all_reduce.py`):
    the size / mode conditions that send an all-reduce to the custom kernel or to RCCL. One open
    question this can answer by reading: whether `ncclDevKernel_Generic_1` at EP8 is an all-reduce
    that exceeded the custom-AR limit or another collective (the two source reports label it
    differently).
  - Logs: `grep -c 'FlyDSL sparse MLA decode declined' runtime.log`, the `Max running requests is
    reset to` line, the `#tokens` KV pool line, the MoE runner / quant-method lines.
  - Upstream: `gh search issues --repo sgl-project/sglang "ep-size dp-attention decode"`,
    `gh search prs --repo sgl-project/sglang "moe ep tp all-reduce dp attention"`,
    `gh search prs --repo ROCm/aiter "custom all reduce"`; read the hits before spending GPU time.
  - Trace already available on GLM-5.2: the EP8 C=256 graph-OFF trace with launch signatures
    (handoff:profile-ep8-c256-decode) gives per-layer call rhythm; count collective launches per
    layer there before taking a new profile.

## Related

- handoff:tool-inprocess-step-bench (the bench used here)
- handoff:profile-ep8-c256-decode (EP8 C=256 profile: top-10, graph ON vs OFF)
- handoff:profile-pr51-50-54-c256 (EP1 C=256 profile and PR #51/#50/#54 evaluation)
- handoff:sweep-tp4-noep-dpa, handoff:sweep-tp4-highconc-ep, handoff:sweep-tp4-ep4-dpa (TP4 EP
  curves; same method, separate curves)
- handoff:sweep-isl-300k-fraction-c64, handoff:sweep-isl-500k-fraction-c48 (later TP8/EP1 sweeps
  that adopted EP1 and shuffled order)
- handoff:kernel-profiling-overview
- pdx:decode-step-anatomy, pdx:tools, pdx:kernels, pdx:aiter-gemm-retune, pdx:kf-decode-overlay

## Sources

- pack-up "TP8 DPA EP8 vs EP1 sweep" (2026-09-14): README, REPRODUCE, environment, notes,
  results/REPORT.md, results/sweep_summary (EP8 and EP1 CSVs), scripts.
- consolidated report "TP8 dpa-on EP8-vs-EP1 C48-320 bench and C256 profiling" (2026-09-15).
- pack-up "TP8 EP8 DPA C256 decode profiling" (2026-09-15): REPRODUCE, top-10 analysis.
- report "TP8 dpa-on EP1 C256 PR51-50-54 bench and profiling" (2026-09-15): sections 2, 6, 7.
- research notes T7 (sweeps) and T4 (profiling instances) of this knowledge base.
