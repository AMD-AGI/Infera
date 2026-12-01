# SGLang dense-GEMM tuning, DSv4.1-Flash prefill (P2D2 P engine), MI355X — 2026-11-30

Bottom line: the SGLang prefill dense GEMMs do **not** run from an aiter tuned CSV. At M >= 2048 they run an in-tree
FlyDSL kernel whose config comes from a heuristic. Across the 7 prefill shapes that heuristic already matches the best
in-tree config and the aiter tuned rows to within ~1%, with one exception: **attn.wq_b (N=32768, K=1280)**. aiter's
tuned `flydsl_mxpsh` kernel takes that shape from 792 to 675 us/call (-14.7%, GPU kernel time, trace) [FH]. Enabling
it costs one overlay file plus one env. The router-gate bf16 GEMM (M=32768, N=384, K=5120) had no tuned row. Tuning
it moved the kernel from 118.8 to 107.5 us [FH trace], but its tool2 per-op row went *up* (2.37 -> 2.50 ms) and we do
not know why. TTFT moved -0.7 ms (373.9 -> 373.2 ms, mean of 2+2 runs), which is inside run-to-run noise (~1 ms).

Node smci355-ccs-aus-n04-29, GPUs 2,3, image lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111 (sglang 6be0d75ae,
aiter 285579b62, flydsl 0.4.0). Containers yihou-inproc-gemm-a (tuning) and yihou-inproc-gemm-b (verification; this is
the round-4 container plus the overlay below). Node work dir: `/data/yihou/moefix_20261130/gemmtune/`.

## 1. Which kernel each dense GEMM uses (`--fp8-gemm-backend aiter`, 32x32 ue8m0 block-fp8 checkpoint) [FH code + trace]

- The checkpoint has `weight_block_size [32,32]` and `scale_fmt ue8m0`. `fp8_utils.resolve_block_fp8_mxfp8_backend`
  maps that to `GFX95_MXFP8_AITER` on gfx950 + aiter (the MXFP8 route, not the 128x128 blockscale CK route).
- `layers/quantization/fp8_hip.py apply_dense`: when the layer has FlyDSL scales and **M >= 2048**
  (`_FLYDSL_MXFP8_MIN_M`), the GEMM goes to the in-tree `sglang/kernels/ops/gemm/mxfp8_flydsl_gfx95.mxfp8_gemm`.
  There is **no CSV** on this path. `block_m` is 128 or 256, picked by `_default_block_m`, and `xcd_swizzle=4` is
  fixed. Trace kernel names: `flydsl_mxfp8_gemm_256x256_x4_k*`.
- When M < 2048 (the 128-row late-layer tail, layers 20-39), the GEMM goes to `aiter.gemm_a8w8_blockscale` (group32).
  The table is `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_GROUP32` (aiter default csv, empty) merged with
  `model_configs/dsv41_a8w8_blockscale_group32_tuned_gemm.csv`. All 18 dsv41 shapes have rows for M=1..32768, but
  every row is `libtype=triton, kernelId 0`. The trace shows `_gemm_afp8wfp8_kernel_*` at 11-22 us/call, about
  1.5 ms per chunk in total.
- `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1` (default off) keeps weights (16,16)-preshuffled and **disables the in-tree
  FlyDSL path for every M**. All M then go to `gemm_a8w8_blockscale_bpreshuffle`, whose table is
  `AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE`. In-image that table merges
  `model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv`, which has FlyDSL rows for every dsv41
  shape at M up to 16384.
- wo_a uses a different path: an aiter batched GEMM (`bmm_a8w8_mxscale_t256x256x128...`, 515 us x 20 per chunk), with
  table `batched_gemm_a8w8_blockscale_mxscale_bpreshuffle` + `dsv4_...`. **Not tuned in this round.**
- Router gate (bf16, `ffn.gate.weight [384,5120]`): aiter `tuned_gemm` (`AITER_CONFIG_GEMM_BF16`; SGLang writes its
  in-tree rows into `/tmp/sglang_aiter_intree_0/bf16.*.csv`). runtime.log, both ranks:
  `shape is M:32768, N:384, K:5120 ... not found tuned config ... using torch solution:0`. Kernel `Cijk_..._MT384x128x64`
  (hipBLASLt default).
- Other bf16 GEMMs (compressor wkv/wgate 512x5120, indexer weights_proj 32x5120 and wk 128x512) produced no "not
  found" line. Not tuned.

## 2. Prefill shapes (M=16384 per rank, layers 0-19; M=128 tail, layers 20-39) [FH safetensors + trace]

| GEMM | N | K | calls/chunk at M=16384 | tuned row today |
|---|---|---|---|---|
| attn.wqkv_a (wq_a+wkv) | 1792 | 5120 | 20 | none: in-tree FlyDSL heuristic (aiter rows exist only for the off-by-default preshuffle route) |
| attn.wq_b | 32768 | 1280 | 20 | same |
| indexer.wq_b | 4096 | 1280 | 3 | same |
| attn.wo_b | 5120 | 8192 | 20 | same |
| shared gate_up (w1+w3) | 4608 | 5120 | 20 | same |
| shared down | 5120 | 2304 | 20 | same |
| engram.wkv (layers 1, 14) | 25600 | 6144 | 2 | same |
| router gate (bf16) | 384 | 5120 | 20 at M=32768 (gathered) | **missing** ("not found tuned config") |

## 3. Per-shape GPU time (us/call)

Microbench `ab_mxfp8.py`: 5 interleaved rounds, 20 back-to-back calls per event pair, GPU 3 (`data/ab2_batched.tsv`).
Trace column: kernel time from the tool2 `--trace` eager forward (`data/kernels_g_*_trace.tsv`).

| shape (M=16384) | in-tree FlyDSL default | best in-tree (bm/xcd) | aiter preshuf (tuned table) | trace before -> after |
|---|---|---|---|---|
| wqkv_a 1792x5120 | 127.9 | 127.6 (256/8) | 132.5 | 233.4 avg incl. gate_up, unchanged |
| **wq_b 32768x1280** | **794.3** | 729.9 (256/2) | **694.4** | **~792 -> 675.5 (flydsl_mxpsh_128x256x128_w2_x4)** |
| idx wq_b 4096x1280 | 86.1 | 85.5 (256/8) | 90.0 | 100 (kept on in-tree) |
| wo_b 5120x8192 | 500.6 | 502.7 | 519.0 | 503.9 -> 504.0 |
| gate_up 4608x5120 | 320.3 | 320.2 | 329.7 | (in k5120 row) |
| down 5120x2304 | 164.5 | 163.9 | 169.1 | 172.8 -> 171.5 |
| engram 25600x6144 | 1912.7 | 1906.5 | 1964.3 | 1943.8 -> 1946.9 |
| router bf16 32768x384x5120 | hipBLASLt default 126.7 (tuner pre) | tuned hipBLASLt sol 21609: 106.1 | - | 118.8 -> 107.5 |
| wq_b tail M=128 | triton g32 | - | tuned bmm t128x128 (12.8-13.3 in table) | 13.97 -> 12.72 |

- The microbench measures M=128 aiter routes at 49-55 us. That is host overhead, not GPU time (trace GPU time is
  11-22 us), so M=128 microbench numbers are not usable.
- Turning on `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE=1` for every shape is a net loss: aiter preshuf is 3-5% slower than
  the in-tree kernel on 6 of 7 shapes.
- The aiter retune (`csrc/gemm_a8w8_mxfp8_bpreshuffle/gemm_a8w8_mxfp8_bpreshuffle_tune.py --mxscale_table`, 719
  candidates) for wq_b gave the same top-2 as the in-image row: `mxpsh_128x256x128 w2_x4` 720.5 vs `w0_x4` 721.7 us,
  against 828 us for the 8w_256x256 family that the in-tree kernel belongs to (`data/mxscale_profile_wq_b.csv`).
  The full 14-shape retune was stopped after 22 min because the A/B already showed no gain on the other shapes.
- bf16 tuner: `csrc/gemm_a16w16/gemm_a16w16_tune.py --with-hipblaslt --compare`, 5943 candidates, result 126.73 ->
  111.05 us (+12.4%).

## 4. tool2 per-op prefill (16k/rank, ms per chunk), same preset/env/P3 overlay as round 4, GPUs 2,3

| op | round 4 (GPUs 0,1) | base 1 | base 2 | tuned 1 | tuned 2 | delta (tuned - base, mean) |
|---|---|---|---|---|---|---|
| TTFT | 371.5 | 373.6 | 374.2 | 373.4 | 373.0 | -0.7 (noise level) |
| attn.wq_b | 16.49 | 16.99 | 16.81 | 15.70 | 15.76 | **-1.17** |
| attn.wo_b | 14.64 | 14.70 | 14.56 | 14.70 | 14.34 | -0.11 |
| mlp.shared_experts | 13.16 | 13.23 | 13.31 | 13.25 | 13.04 | -0.13 |
| attn.wqkv_a | 2.95 | 3.01 | 3.04 | 3.00 | 3.03 | 0 |
| mlp.gate | 2.35 | 2.36 | 2.39 | 2.49 | 2.50 | **+0.12** |

Trace TTFT was 374.7 before and 372.8 after. Summed over the trace, GEMM GPU kernel time per chunk changed by -2.6 ms
(wq_b -2.34, router -0.23, wq_b tail -0.03).

Open, not explained:
- (a) wq_b per-op (graph replay) gained 1.17 ms while the trace kernels gained 2.34 ms.
- (b) mlp.gate per-op rose by 0.12 ms while its kernel fell 11 us/call. The measurement that would explain it is a
  kernel trace of the mlp.gate graph replay.
- (c) Host-side runtime calls in the tuned trace rose (hipPointerGetAttribute +11.8 ms, hipModuleLaunchKernel
  +6.6 ms of CPU time, from the aiter preshuffle/hipb_mm wrappers). The 2 runs here do not resolve whether that
  matters for serving TTFT.

## 5. Enable in serving (s3_pd_lib3.sh, prefill only)

Copy `overlay/mxfp8_aiter_gfx95.py` and `csv/*.csv` to the serving node, under `$GT`. The overlay is upstream
6be0d75ae plus an `SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_NK="NxK,..."` allowlist; leaving that env unset keeps the
upstream behaviour, so mounting it on D is harmless.

```bash
PD_VOLS="$GT/mxfp8_aiter_gfx95.py:/sgl-workspace/sglang/python/sglang/kernels/ops/gemm/mxfp8_aiter_gfx95.py \
$GT/a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.dsv41_prefill.csv:/gt/mx.csv"
PD_P_ENV="-e SGLANG_USE_AITER_MOE_GU_ITLV=0 -e SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE_NK=32768x1280 \
-e AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE=/gt/mx.csv"
# optional router row (kernel -11 us/call, per-op +0.12 ms, unresolved): add
#   $GT/bf16_tuned_gemm.dsv41_router.csv:/gt/bf16.csv to PD_VOLS and -e AITER_CONFIG_GEMM_BF16=/gt/bf16.csv to PD_P_ENV
```

The wq_b win comes from the overlay + NK env alone. The in-image dsv41 mxscale table already holds an equivalent
row (w0_x4, which ties w2_x4), so the mx.csv mount is optional. A user-set `AITER_CONFIG_*` disables aiter's
model_configs merge and SGLang's in-tree rows. For that reason both csv files are **full** tables built by
`build_tables.py`:
- mxscale: aiter merged table, with our 2 wq_b rows replacing the same keys (2460 rows).
- bf16: aiter merged table + SGLang in-tree rows + our router row (5037 rows).

| file | md5 |
|---|---|
| csv/a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.dsv41_prefill.csv | e6f521d2ac47bead54ad32ef058f75f7 |
| csv/bf16_tuned_gemm.dsv41_router.csv | 0ab64d249bc8a04653c14ac8bb597fbb |
| csv/mxscale_tuned_wq_b.csv (raw tuner rows) | e20ebf95280b82049cda458b018d0ec0 |
| csv/bf16_tuned_router_candidate.csv (raw tuner row) | 7353187d8d7720399ed069b978568b2d |
| overlay/mxfp8_aiter_gfx95.py | 346a5e95d4e4c9a04ba459a15b3bed9e |

## 6. Files
- `sweep_mxfp8.py` (grid sweep, `data/sweep1.tsv`); `ab_mxfp8.py` (interleaved A/B: `data/ab1_*` is per-call synced,
  `data/ab2_batched.tsv` is batched).
- `build_tables.py`, `run_verify.sh` (the 6 tool2 runs), `cmp.py` (report diff).
- `data/g_*.md` (tool2 reports), `data/kernels_g_*_trace.tsv`, `data/verify.log`.
- tool2 results on the node: `/data/yihou/moefix_20261130/gemmtune/work/iterations/g_*`.

Not done: wo_a batched GEMM retune (`csrc/bmm_a8w8_mxscale/bmm_a8w8_mxscale_bpreshuffle_tune.py`), the other bf16
GEMMs, GPU-time-correct tuning of the M=128 tail, and an e2e serving A/B.
