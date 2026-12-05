# feat(sglang): DeepSeek-V4.1-Flash's MXFP8 linears at decode rows on gfx950's aiter route

<!-- DRAFT. GPU validation, sglang-test and the e2e A/B have not run yet (see "Not run"). -->

## Since `bdd656697` (head `600448ee5`)

One commit on top; the sections below this one describe `bdd656697` and are superseded where they differ
(workload counts, the per-workload numbers, the kernel description).

**Round-3 kernels.** The vendored `kernel.py` now carries the kernel search's round-3 head (Forge `02f7f9d`; round 2
was `950c607`), ported the same way as round 2: split-1 paths only, `aiter` imports and the K-split arguments removed.
- ring kernel: `A8` (8-row M-blocks on the 16-row MFMA tile: an 8-row activation copy, rows 8-15 never stored), used
  by wqkv_a at 6 and 12 rows;
- ragged ring kernel: `PF` (each step's LDS fragments read during the previous step; down / gate_up at 240 rows) and
  `A_REG` (activation tiles straight into the MFMA operand layout; in the kernel, no table row uses it);
- new configs: wqkv_a 156-240 (one-wave, 7- / 6-slot ring), gate_up 18 and 60, down 72-96; ragged-ring rows for down
  108 / 120 / 240 and gate_up 240;
- still out (as in round 2, they need the persistent split-K counter buffer): wo_b 6-60 (ring, K split 3-4, the
  round-3 ragged K windows), wo_b 72-120 / 240 and gate_up 72-120 (aiter's plain kernel with a fused K split).

Offline check (no GPU): every one of the 42 distinct configs the tables can launch (verify and draft rows) compiled for
gfx950 (Triton 3.8.0, `GPUTarget("hip", "gfx950", 64)`), next to the Forge `02f7f9d` kernels at the same configs
(split 1): the AMDGCN instruction streams are identical in all 42; only the kernel-argument metadata differs (the ring
kernel's two unused pointer arguments). Largest LDS use 147456 bytes. The vendored tables equal Forge `02f7f9d`'s
split-1 ring / ragged rows (checked by script). Every listed workload resolves to a config.

**Serving coverage (fixes from the c320 run on the 0.5.23 image).** The decode engine called `mxfp8_linear` at 11
(n, k); this PR covers 5 of them.
- The 6 others -- n1280_k5120, n512_k5120 (draft-like rows: multiples of 5), n1536_k5120, n5120_k15360 (rows 6-294
  every 6), n25600_k6144, n4096_k1280 -- have no kernel-search config: the search's workset was the 5 shapes below.
  They get no schema and stay on SGLang's path (the route falls back `no_workload`), on purpose. Which layer each is:
  not determined (an export run names the call target).
- Draft rows (DSpark draft = 5 x batch) were called on wq_b, gate_up, down and wo_b and listed nowhere. Added: 47 draft
  rows at 5-200, each on the config of the next listed verify row at most 11 rows up (`_DRAFT` in `kernel.py`).
  These configs were not tuned or timed at those rows; validation decides which stay.
- Verify rows: + gate_up 18, 60 (new configs) and 240 (ragged, PF); - wqkv_a 36, 72, 120 and wq_b 18 (configs unchanged
  in round 3; `aklr validate` on the 0.5.23 image measured them at 1.042x, 1.037x, 1.031x, 1.047x).
  wqkv_a 6, 192, 240 (0.5.23: 1.045x / 1.035x / 1.003x with the round-2 configs) stay: their configs changed.
- Rows above 240 (graph batches 44-256, captured; at c320 97% of decode steps ran <= 40 requests per rank): not added,
  no kernel-search config.

| schema | layer | workloads at `bdd656697` | now (verify + draft) |
|---|---|---|---|
| `mxfp8_linear_n1792_k5120` | wqkv_a | 19 | 16 + 0 |
| `mxfp8_linear_n32768_k1280` | wq_b | 18 | 17 + 15 |
| `mxfp8_linear_n5120_k8192` | wo_b | 3 | 3 + 3 |
| `mxfp8_linear_n4608_k5120` | gate_up | 12 | 14 + 12 |
| `mxfp8_linear_n5120_k2304` | down | 21 | 21 + 17 |
| total | | 73 | 71 + 47 = 118 |

<details><summary>Per workload: Forge round-3 re-measure (MI355X, aiter 581579ab, not aklr) and the 0.5.23 validate of the round-2 kernel</summary>

```text
## mxfp8_linear_n1792_k5120 (wqkv_a), 16 workloads
  m=6    ring   Forge r3 1.305x  4.360 us vs 5.690 us         0.5.23 validate (round-2 kernel): 1.045
  m=12   ring   Forge r3 1.298x  4.310 us vs 5.597 us         0.5.23 validate (round-2 kernel): 1.142
  m=18   ring   Forge r3 1.245x  4.590 us vs 5.714 us         0.5.23 validate (round-2 kernel): 1.169
  m=24   ring   Forge r3 1.270x  4.617 us vs 5.864 us         0.5.23 validate (round-2 kernel): 1.186
  m=30   ring   Forge r3 1.182x  5.038 us vs 5.953 us         0.5.23 validate (round-2 kernel): 1.188
  m=42   ring   Forge r3 1.237x  5.478 us vs 6.778 us         0.5.23 validate (round-2 kernel): 1.186
  m=48   ring   Forge r3 1.246x  5.463 us vs 6.805 us         0.5.23 validate (round-2 kernel): 1.201
  m=60   ring   Forge r3 1.061x  6.503 us vs 6.899 us         0.5.23 validate (round-2 kernel): 1.067
  m=108  ring   Forge r3 1.260x  6.996 us vs 8.818 us         0.5.23 validate (round-2 kernel): 1.309
  m=132  ring   Forge r3 1.228x  7.971 us vs 9.792 us         0.5.23 validate (round-2 kernel): 1.247
  m=144  ring   Forge r3 1.192x  8.312 us vs 9.908 us         0.5.23 validate (round-2 kernel): 1.229
  m=156  ring   Forge r3 1.128x  8.876 us vs 10.015 us        0.5.23 validate (round-2 kernel): 1.08
  m=168  ring   Forge r3 1.134x  8.987 us vs 10.192 us        0.5.23 validate (round-2 kernel): 1.06
  m=180  ring   Forge r3 1.146x  9.000 us vs 10.312 us        0.5.23 validate (round-2 kernel): 1.05
  m=192  ring   Forge r3 1.156x  9.018 us vs 10.422 us        0.5.23 validate (round-2 kernel): 1.035
  m=240  ring   Forge r3 1.156x  9.283 us vs 10.730 us        0.5.23 validate (round-2 kernel): 1.003
## mxfp8_linear_n32768_k1280 (wq_b), 32 workloads
  m=5    ring   Forge r3 draft row, config of m=6, not timed  0.5.23 validate (round-2 kernel): -
  m=6    ring   Forge r3 1.214x  7.894 us vs 9.582 us         0.5.23 validate (round-2 kernel): 1.151
  m=10   ring   Forge r3 draft row, config of m=12, not timed 0.5.23 validate (round-2 kernel): -
  m=12   ring   Forge r3 1.159x  8.196 us vs 9.496 us         0.5.23 validate (round-2 kernel): 1.069
  m=15   ragged Forge r3 draft row, config of m=24, not timed 0.5.23 validate (round-2 kernel): -
  m=20   ragged Forge r3 draft row, config of m=24, not timed 0.5.23 validate (round-2 kernel): -
  m=24   ragged Forge r3 1.157x  8.970 us vs 10.379 us        0.5.23 validate (round-2 kernel): 1.077
  m=25   ragged Forge r3 draft row, config of m=30, not timed 0.5.23 validate (round-2 kernel): -
  m=30   ragged Forge r3 1.206x  8.798 us vs 10.609 us        0.5.23 validate (round-2 kernel): 1.107
  m=40   ragged Forge r3 draft row, config of m=48, not timed 0.5.23 validate (round-2 kernel): -
  m=48   ragged Forge r3 1.054x  9.667 us vs 10.193 us        0.5.23 validate (round-2 kernel): 1.056
  m=70   ragged Forge r3 draft row, config of m=72, not timed 0.5.23 validate (round-2 kernel): -
  m=72   ragged Forge r3 1.232x  10.629 us vs 13.100 us       0.5.23 validate (round-2 kernel): 1.264
  m=80   ragged Forge r3 draft row, config of m=84, not timed 0.5.23 validate (round-2 kernel): -
  m=84   ragged Forge r3 1.220x  10.896 us vs 13.297 us       0.5.23 validate (round-2 kernel): 1.246
  m=90   ragged Forge r3 draft row, config of m=96, not timed 0.5.23 validate (round-2 kernel): -
  m=96   ragged Forge r3 1.198x  11.261 us vs 13.488 us       0.5.23 validate (round-2 kernel): 1.247
  m=100  ragged Forge r3 draft row, config of m=108, not timed 0.5.23 validate (round-2 kernel): -
  m=108  ragged Forge r3 1.212x  11.358 us vs 13.763 us       0.5.23 validate (round-2 kernel): 1.223
  m=110  ragged Forge r3 draft row, config of m=120, not timed 0.5.23 validate (round-2 kernel): -
  m=120  ragged Forge r3 1.112x  11.773 us vs 13.090 us       0.5.23 validate (round-2 kernel): 1.128
  m=130  ragged Forge r3 draft row, config of m=132, not timed 0.5.23 validate (round-2 kernel): -
  m=132  ragged Forge r3 1.236x  13.010 us vs 16.085 us       0.5.23 validate (round-2 kernel): 1.303
  m=140  ragged Forge r3 draft row, config of m=144, not timed 0.5.23 validate (round-2 kernel): -
  m=144  ragged Forge r3 1.215x  13.449 us vs 16.346 us       0.5.23 validate (round-2 kernel): 1.318
  m=150  ragged Forge r3 draft row, config of m=156, not timed 0.5.23 validate (round-2 kernel): -
  m=156  ragged Forge r3 1.266x  13.559 us vs 17.163 us       0.5.23 validate (round-2 kernel): 1.243
  m=160  ragged Forge r3 draft row, config of m=168, not timed 0.5.23 validate (round-2 kernel): -
  m=168  ragged Forge r3 1.157x  14.476 us vs 16.743 us       0.5.23 validate (round-2 kernel): 1.318
  m=180  ragged Forge r3 1.214x  14.534 us vs 17.637 us       0.5.23 validate (round-2 kernel): 1.324
  m=192  ragged Forge r3 1.157x  14.876 us vs 17.217 us       0.5.23 validate (round-2 kernel): 1.32
  m=240  ragged Forge r3 1.225x  16.694 us vs 20.445 us       0.5.23 validate (round-2 kernel): 1.117
## mxfp8_linear_n4608_k5120 (gate_up), 26 workloads
  m=5    ring   Forge r3 draft row, config of m=6, not timed  0.5.23 validate (round-2 kernel): -
  m=6    ring   Forge r3 1.200x  6.526 us vs 7.829 us         0.5.23 validate (round-2 kernel): 1.088
  m=10   ring   Forge r3 draft row, config of m=12, not timed 0.5.23 validate (round-2 kernel): -
  m=12   ring   Forge r3 1.106x  7.148 us vs 7.905 us         0.5.23 validate (round-2 kernel): 1.089
  m=15   ring   Forge r3 draft row, config of m=18, not timed 0.5.23 validate (round-2 kernel): -
  m=18   ring   Forge r3 1.063x  7.504 us vs 7.979 us         0.5.23 validate (round-2 kernel): -
  m=20   ring   Forge r3 draft row, config of m=24, not timed 0.5.23 validate (round-2 kernel): -
  m=24   ring   Forge r3 1.049x  7.870 us vs 8.258 us         0.5.23 validate (round-2 kernel): 1.086
  m=25   ring   Forge r3 draft row, config of m=30, not timed 0.5.23 validate (round-2 kernel): -
  m=30   ring   Forge r3 1.097x  7.811 us vs 8.569 us         0.5.23 validate (round-2 kernel): 1.168
  m=35   ring   Forge r3 draft row, config of m=36, not timed 0.5.23 validate (round-2 kernel): -
  m=36   ring   Forge r3 1.157x  8.839 us vs 10.223 us        0.5.23 validate (round-2 kernel): 1.227
  m=40   ring   Forge r3 draft row, config of m=42, not timed 0.5.23 validate (round-2 kernel): -
  m=42   ring   Forge r3 1.153x  8.849 us vs 10.202 us        0.5.23 validate (round-2 kernel): 1.227
  m=48   ring   Forge r3 1.137x  9.067 us vs 10.314 us        0.5.23 validate (round-2 kernel): 1.225
  m=50   ring   Forge r3 draft row, config of m=60, not timed 0.5.23 validate (round-2 kernel): -
  m=60   ring   Forge r3 1.095x  9.599 us vs 10.512 us        0.5.23 validate (round-2 kernel): -
  m=130  ring   Forge r3 draft row, config of m=132, not timed 0.5.23 validate (round-2 kernel): -
  m=132  ring   Forge r3 1.345x  11.708 us vs 15.745 us       0.5.23 validate (round-2 kernel): 1.115
  m=140  ring   Forge r3 draft row, config of m=144, not timed 0.5.23 validate (round-2 kernel): -
  m=144  ring   Forge r3 1.262x  12.779 us vs 16.131 us       0.5.23 validate (round-2 kernel): 1.145
  m=150  ring   Forge r3 draft row, config of m=156, not timed 0.5.23 validate (round-2 kernel): -
  m=156  ring   Forge r3 1.163x  14.016 us vs 16.304 us       0.5.23 validate (round-2 kernel): 1.137
  m=160  ring   Forge r3 draft row, config of m=168, not timed 0.5.23 validate (round-2 kernel): -
  m=168  ring   Forge r3 1.137x  14.774 us vs 16.793 us       0.5.23 validate (round-2 kernel): 1.114
  m=240  ragged Forge r3 1.138x  17.866 us vs 20.336 us       0.5.23 validate (round-2 kernel): 1.128
## mxfp8_linear_n5120_k2304 (down), 38 workloads
  m=5    ring   Forge r3 draft row, config of m=6, not timed  0.5.23 validate (round-2 kernel): -
  m=6    ring   Forge r3 1.700x  3.963 us vs 6.737 us         0.5.23 validate (round-2 kernel): 1.304
  m=10   ring   Forge r3 draft row, config of m=12, not timed 0.5.23 validate (round-2 kernel): -
  m=12   ring   Forge r3 1.628x  4.158 us vs 6.768 us         0.5.23 validate (round-2 kernel): 1.204
  m=15   ring   Forge r3 draft row, config of m=18, not timed 0.5.23 validate (round-2 kernel): -
  m=18   ring   Forge r3 1.362x  4.357 us vs 5.934 us         0.5.23 validate (round-2 kernel): 1.433
  m=20   ring   Forge r3 draft row, config of m=24, not timed 0.5.23 validate (round-2 kernel): -
  m=24   ring   Forge r3 1.369x  4.397 us vs 6.021 us         0.5.23 validate (round-2 kernel): 1.378
  m=25   ring   Forge r3 draft row, config of m=30, not timed 0.5.23 validate (round-2 kernel): -
  m=30   ring   Forge r3 1.267x  4.742 us vs 6.010 us         0.5.23 validate (round-2 kernel): 1.362
  m=35   ring   Forge r3 draft row, config of m=36, not timed 0.5.23 validate (round-2 kernel): -
  m=36   ring   Forge r3 1.229x  5.188 us vs 6.376 us         0.5.23 validate (round-2 kernel): 1.418
  m=40   ring   Forge r3 draft row, config of m=42, not timed 0.5.23 validate (round-2 kernel): -
  m=42   ring   Forge r3 1.205x  5.349 us vs 6.446 us         0.5.23 validate (round-2 kernel): 1.419
  m=48   ring   Forge r3 1.211x  5.414 us vs 6.556 us         0.5.23 validate (round-2 kernel): 1.418
  m=50   ring   Forge r3 draft row, config of m=60, not timed 0.5.23 validate (round-2 kernel): -
  m=60   ring   Forge r3 1.172x  5.696 us vs 6.676 us         0.5.23 validate (round-2 kernel): 1.384
  m=70   ring   Forge r3 draft row, config of m=72, not timed 0.5.23 validate (round-2 kernel): -
  m=72   ring   Forge r3 1.551x  5.785 us vs 8.970 us         0.5.23 validate (round-2 kernel): 1.484
  m=80   ring   Forge r3 draft row, config of m=84, not timed 0.5.23 validate (round-2 kernel): -
  m=84   ring   Forge r3 1.489x  6.052 us vs 9.009 us         0.5.23 validate (round-2 kernel): 1.73
  m=90   ring   Forge r3 draft row, config of m=96, not timed 0.5.23 validate (round-2 kernel): -
  m=96   ring   Forge r3 1.422x  6.316 us vs 8.981 us         0.5.23 validate (round-2 kernel): 1.729
  m=100  ragged Forge r3 draft row, config of m=108, not timed 0.5.23 validate (round-2 kernel): -
  m=108  ragged Forge r3 1.384x  6.825 us vs 9.447 us         0.5.23 validate (round-2 kernel): 1.266
  m=110  ragged Forge r3 draft row, config of m=120, not timed 0.5.23 validate (round-2 kernel): -
  m=120  ragged Forge r3 1.398x  6.823 us vs 9.540 us         0.5.23 validate (round-2 kernel): 1.267
  m=130  ring   Forge r3 draft row, config of m=132, not timed 0.5.23 validate (round-2 kernel): -
  m=132  ring   Forge r3 1.407x  6.638 us vs 9.340 us         0.5.23 validate (round-2 kernel): 1.231
  m=140  ring   Forge r3 draft row, config of m=144, not timed 0.5.23 validate (round-2 kernel): -
  m=144  ring   Forge r3 1.330x  6.810 us vs 9.057 us         0.5.23 validate (round-2 kernel): 1.228
  m=150  ring   Forge r3 draft row, config of m=156, not timed 0.5.23 validate (round-2 kernel): -
  m=156  ring   Forge r3 1.312x  7.148 us vs 9.378 us         0.5.23 validate (round-2 kernel): 1.231
  m=160  ring   Forge r3 draft row, config of m=168, not timed 0.5.23 validate (round-2 kernel): -
  m=168  ring   Forge r3 1.262x  7.446 us vs 9.395 us         0.5.23 validate (round-2 kernel): 1.232
  m=180  ring   Forge r3 1.213x  7.826 us vs 9.494 us         0.5.23 validate (round-2 kernel): 1.221
  m=192  ring   Forge r3 1.180x  7.915 us vs 9.337 us         0.5.23 validate (round-2 kernel): 1.218
  m=240  ragged Forge r3 1.302x  8.611 us vs 11.210 us        0.5.23 validate (round-2 kernel): 1.133
## mxfp8_linear_n5120_k8192 (wo_b), 6 workloads
  m=130  ring   Forge r3 draft row, config of m=132, not timed 0.5.23 validate (round-2 kernel): -
  m=132  ring   Forge r3 1.290x  17.808 us vs 22.978 us       0.5.23 validate (round-2 kernel): 1.127
  m=140  ring   Forge r3 draft row, config of m=144, not timed 0.5.23 validate (round-2 kernel): -
  m=144  ring   Forge r3 1.300x  18.315 us vs 23.812 us       0.5.23 validate (round-2 kernel): 1.177
  m=150  ring   Forge r3 draft row, config of m=156, not timed 0.5.23 validate (round-2 kernel): -
  m=156  ring   Forge r3 1.260x  19.136 us vs 24.108 us       0.5.23 validate (round-2 kernel): 1.187
```

</details>

**CPU checks at `600448ee5`**: `python -m aklr export check` rc=0; `aklr validate --base upstream/main --validators
audit`: passed, 5 schemas, findings 0; `pytest tests -q`: 1693 passed, 368 skipped (as at `bdd656697`);
`pre-commit run --files <changed>`: passed.

**Still unverified on GPU (all of this commit):** the round-3 kernels have not run under `aklr validate` (accuracy or
speed) on the 0.5.23 image; the 47 draft rows have never been timed anywhere; the Forge numbers above are against aiter
`581579ab`, the PR's baseline is the image's aiter `285579b6` (round 2 showed the two differ by row: wqkv_a 1.003-1.309x
in validate vs 1.058-1.287x in Forge). Any workload under 1.05x or inaccurate in validate is to be dropped before review
(same command as in Not run). sglang-test and the e2e A/B: not run.

## Why

At decode, DeepSeek-V4.1-Flash's dense projections (wqkv_a, wq_b, wo_b and the shared expert's gate_up / down) run
SGLang's `aiter_mxfp8_blockscaled_linear` (`--fp8-gemm-backend aiter`), i.e. aiter's `gemm_a8w8_blockscale` on
1 x 32 / 32 x 32 ue8m0 operands with aiter's tuned Triton configs.
This PR adds an op for that call and two Gluon kernels tuned per (n, k, m) at the DSpark verify row counts
(6 x decode batch), served through a route on the same SGLang function, without touching SGLang or aiter.

## Scope

- **New contract `mxfp8_linear@1.0`** (`aklr/plugins/sglang/layers/mxfp8_linear/`): `out = (x * x_scale) @ (w * w_scale).T`
  in bf16, x fp8 e4m3 [m, k] with a ue8m0 scale per 1 x 32, w a plain (not preshuffled) fp8 e4m3 [n, k] with a ue8m0
  scale per 32 x 32 block ([n / 32, k / 32]); baseline = aiter's `gemm_a8w8_blockscale` exactly as SGLang 0.5.23 calls it.
- **Route on `sglang.kernels.ops.gemm.mxfp8_aiter_gfx95.aiter_mxfp8_blockscaled_linear`, `versions=("0.5.23",)`**:
  SGLang's own `mxfp8_operand` (quantizes a bf16 input, or passes the producer's fp8 rows and scales), then the op.
  A preshuffled weight (`SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE`, off by default), a bias, an empty input and
  deterministic inference stay on SGLang; for a bf16 input the op is asked first (stand-ins) so a declined call does
  not quantize twice. Rows SGLang hands to FlyDSL first (>= 2048 under `SGLANG_OPT_HIP_FLYDSL_MXFP8`) never reach the target; every
  other unlisted Point falls back `no_workload`.
- **Five Triton (Gluon) schemas, 73 workloads** (118 since `600448ee5`, see above): DeepSeek-V4.1-Flash on a decode engine with DP attention (attention TP
  1: every rank holds all 64 heads, so wq_b / wo_b are unsharded) and the shared expert unfused (EP),
  at m = 6 x the decode CUDA-graph batch for batch 1-40 (graph batches 1-8, 10-32 step 2, 40):

  | schema | layer | m listed |
  |---|---|---|
  | `mxfp8_linear_n1792_k5120` | wqkv_a (fused wq_a + wkv) | 19 of 21 (not 84, 96) |
  | `mxfp8_linear_n32768_k1280` | wq_b | 18 of 21 (not 36, 42, 60) |
  | `mxfp8_linear_n5120_k8192` | wo_b | 3 of 21 (132, 144, 156) |
  | `mxfp8_linear_n4608_k5120` | shared expert gate_up | 12 of 21 (not 18, 60, 72-120, 180, 192) |
  | `mxfp8_linear_n5120_k2304` | shared expert down | 21 of 21 |

  Rows left out measured under 1.05x in the kernel search, or need a K split (below). One `kernel.py` serves all five:
  an LDS-ring kernel (direct-to-LDS async copies, NBUF slots, scales in registers, optionally wave-uniform weight scales
  and paired activation-scale loads) and a ragged-M ring kernel (main + tail row blocks per weight panel, wq_b 24-240
  rows), each output one scaled-MFMA chain over K in K order, no K split, config per (n, k, m).
- No change to SGLang, aiter, `aklr/core`, recipes or other ops. No new unit test (route logic only; `tests/AGENTS.md`);
  one small Point in `tests/plugins/sglang/cases.py`.

## Tradeoffs

- **No split-K rows.** The kernel search also found split-K configs (wo_b at 6-30 and 72-120 / 240 rows, gate_up at 72-108)
  whose fixed-order fold uses a persistent, self-re-zeroing arrival-counter buffer kept across calls. AKLR's kernel ABI
  keeps nothing between calls, so those rows are not in this PR; a per-call tagged fold (as `deepseek_v4_wo_a`'s kernel
  does) would bring them back in a follow-up.
- **Vendored, not an aiter PR.** The two kernels were developed inside aiter's `gemm_afp8wfp8` Triton module; here they are
  the whole kernel source (no aiter import), with the split-K arguments removed. An aiter PR is not needed for this route.
- The CI e2e recipe `dsv41flash-fp4-tp4` runs attention TP4 (wq_b / wo_b sharded) and fuses the shared expert into the
  MoE (`--enforce-shared-experts-fusion`), so of these five shapes only wqkv_a's (replicated) is expected there (not
  checked with an export run); the e2e below is on a DP-attention decode engine.

## Verification

**Environment**: head `bdd656697`, base `61fb0fce4` (upstream main 2026-12-04). CPU only so far: Python 3.12, torch
2.15.0+cpu, Triton 3.8.0 (PyPI), FlyDSL 0.5.5, pydantic 2.13.4. Kernel numbers below are from the kernel search on MI355X
(gfx950) in `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (SGLang 1.0.0.dev20261201, aiter `581579ab`), not from
`aklr validate`.
**Gate overrides**: none.

### Contracts

```text
$ python -m aklr export check
(no output, rc=0)
```

Workloads: DeepSeek-V4.1-Flash's decode engine in our 2P1D PD deployment (D = TP4, DP attention 4, EP4, DSpark block 5:
a verify step is batch x 6 rows), CUDA-graph batches 1-40 (SGLang 1.0's default buckets 1-8, 10-32 step 2, 40; 0.5.23's not checked),
projection shapes from that engine's operator workset (`wqkv_a` 1792 x 5120, `wq_b` 32768 x 1280, `wo_b` 5120 x 8192,
shared expert `gate_up` 4608 x 5120 / `down` 5120 x 2304). Not yet confirmed by an `AKLR_EXPORT=1` run on 0.5.23
(see Not run). DSpark draft rows (batch x 5) are not listed.

### Declarations

| contract | reference states | baseline calls | upstream @ commit |
|---|---|---|---|
| `mxfp8_linear@1.0` (new) | x and w dequantized exactly in float32 (e4m3 value x 2^(byte - 127); w's scale row = weight row // 32), their product in float32, rounded once to bf16 | `aiter.gemm_a8w8_blockscale(x, w, x_scale.view(uint8), w_scale.view(uint8), dtype=bf16, isBpreshuffled=False)`, what `aiter_mxfp8_blockscaled_linear` calls for a plain weight (`kernels/ops/gemm/mxfp8_aiter_gfx95.py:35-62`); aiter routes uint8 group32 scales to its Triton `gemm_afp8wfp8` | SGLang 0.5.23 @ `297e54fd`; aiter `285579b6` (the image's, `gemm_op_a8w8.py:978-1040`) |

### Kernels

Not yet measured by `aklr validate` (Not run). The kernel search's own re-measure (Forge harness, CUDA graph, vs the
production `gemm_a8w8_blockscale` path on aiter `581579ab`, SQNR vs an fp32 reference):

| contract | schema | measured | accuracy (bound) | speedup (Forge harness, not AKLR) |
|---|---|---|---|---|
| `mxfp8_linear@1.0` | `n1792_k5120/c1f07369` (Triton), 6-240 rows | 19/19 | 19/19 (55.5-55.6 dB in every file; bound `GEMM_BF16_SNR` 45 dB) | 1.058x - 1.287x |
| `mxfp8_linear@1.0` | `n32768_k1280/e747c5af` (Triton), 6-240 rows | 18/18 | 18/18 | 1.066x - 1.272x |
| `mxfp8_linear@1.0` | `n5120_k8192/9ee0facd` (Triton), 132-156 rows | 3/3 | 3/3 | 1.252x - 1.295x |
| `mxfp8_linear@1.0` | `n4608_k5120/0362e48e` (Triton), 6-240 rows | 12/12 | 12/12 | 1.063x - 1.331x |
| `mxfp8_linear@1.0` | `n5120_k2304/8ef3ccc0` (Triton), 6-240 rows | 21/21 | 21/21 | 1.110x - 1.700x |

The vendored `kernel.py` was compiled offline for gfx950 (Triton 3.8.0, `GPUTarget("hip", "gfx950", 64)`) at every one
of its 35 distinct configs, together with the kernel search's original kernels at the same configs (split 1): the
AMDGCN instruction streams are identical; only the ring kernel's kernel-argument metadata differs (two unused pointer
arguments removed). Not a GPU run.

<details><summary>Kernel-search per-workload times (Forge re-measure 2026-12-03, MI355X; not aklr validate)</summary>

```text

## triton/mxfp8_linear_n1792_k5120 (wqkv_a), 19 workloads, Forge 1.058x - 1.287x
  m=6     1.287x  4.431 us vs 5.703 us  sqnr 55.6 dB
  m=12    1.164x  4.898 us vs 5.701 us  sqnr 55.5 dB
  m=18    1.246x  4.600 us vs 5.732 us  sqnr 55.6 dB
  m=24    1.248x  4.633 us vs 5.782 us  sqnr 55.5 dB
  m=30    1.157x  5.063 us vs 5.858 us  sqnr 55.6 dB
  m=36    1.273x  5.310 us vs 6.762 us  sqnr 55.6 dB
  m=42    1.251x  5.451 us vs 6.822 us  sqnr 55.6 dB
  m=48    1.239x  5.484 us vs 6.797 us  sqnr 55.6 dB
  m=60    1.058x  6.512 us vs 6.891 us  sqnr 55.6 dB
  m=72    1.127x  6.627 us vs 7.470 us  sqnr 55.6 dB
  m=108   1.258x  7.000 us vs 8.810 us  sqnr 55.6 dB
  m=120   1.192x  7.349 us vs 8.762 us  sqnr 55.6 dB
  m=132   1.231x  7.983 us vs 9.826 us  sqnr 55.6 dB
  m=144   1.191x  8.308 us vs 9.895 us  sqnr 55.6 dB
  m=156   1.109x  9.016 us vs 10.000 us  sqnr 55.6 dB
  m=168   1.082x  9.438 us vs 10.216 us  sqnr 55.6 dB
  m=180   1.091x  9.470 us vs 10.337 us  sqnr 55.6 dB
  m=192   1.099x  9.502 us vs 10.445 us  sqnr 55.6 dB
  m=240   1.078x  10.016 us vs 10.793 us  sqnr 55.6 dB
  not listed: m=84 1.041x, m=96 1.047x

## triton/mxfp8_linear_n32768_k1280 (wq_b), 18 workloads, Forge 1.066x - 1.272x
  m=6     1.205x  7.973 us vs 9.610 us  sqnr 55.6 dB
  m=12    1.174x  8.091 us vs 9.497 us  sqnr 55.6 dB
  m=18    1.123x  8.432 us vs 9.471 us  sqnr 55.6 dB
  m=24    1.228x  8.497 us vs 10.438 us  sqnr 55.6 dB
  m=30    1.225x  8.709 us vs 10.666 us  sqnr 55.6 dB
  m=48    1.066x  9.578 us vs 10.213 us  sqnr 55.6 dB
  m=72    1.214x  10.870 us vs 13.191 us  sqnr 55.6 dB
  m=84    1.218x  10.999 us vs 13.402 us  sqnr 55.6 dB
  m=96    1.203x  11.280 us vs 13.567 us  sqnr 55.6 dB
  m=108   1.214x  11.345 us vs 13.773 us  sqnr 55.6 dB
  m=120   1.132x  11.701 us vs 13.245 us  sqnr 55.6 dB
  m=132   1.227x  13.173 us vs 16.161 us  sqnr 55.6 dB
  m=144   1.233x  13.374 us vs 16.486 us  sqnr 55.6 dB
  m=156   1.272x  13.587 us vs 17.289 us  sqnr 55.6 dB
  m=168   1.198x  14.001 us vs 16.768 us  sqnr 55.6 dB
  m=180   1.176x  14.643 us vs 17.220 us  sqnr 55.6 dB
  m=192   1.168x  14.900 us vs 17.406 us  sqnr 55.6 dB
  m=240   1.197x  17.083 us vs 20.454 us  sqnr 55.6 dB
  not listed: m=36 1.033x, m=42 1.043x, m=60 1.044x

## triton/mxfp8_linear_n5120_k8192 (wo_b), 3 workloads, Forge 1.252x - 1.295x
  m=132   1.274x  18.110 us vs 23.077 us  sqnr 55.6 dB
  m=144   1.295x  18.397 us vs 23.826 us  sqnr 55.6 dB
  m=156   1.252x  19.270 us vs 24.121 us  sqnr 55.6 dB
  not listed: m=6 1.040x, m=12 1.025x, m=18 1.027x, m=24 1.030x, m=30 1.013x, m=36 1.029x, m=42 1.027x, m=48 1.018x, m=60 1.010x, m=72 1.175x, m=84 1.184x, m=96 1.184x, m=108 1.107x, m=120 1.085x, m=168 1.020x, m=180 0.997x, m=192 0.999x, m=240 1.288x

## triton/mxfp8_linear_n4608_k5120 (gate_up), 12 workloads, Forge 1.063x - 1.331x
  m=6     1.205x  6.545 us vs 7.886 us  sqnr 55.5 dB
  m=12    1.111x  7.165 us vs 7.957 us  sqnr 55.6 dB
  m=24    1.065x  7.746 us vs 8.253 us  sqnr 55.6 dB
  m=30    1.097x  7.828 us vs 8.589 us  sqnr 55.6 dB
  m=36    1.154x  8.875 us vs 10.243 us  sqnr 55.6 dB
  m=42    1.153x  8.868 us vs 10.229 us  sqnr 55.6 dB
  m=48    1.143x  9.050 us vs 10.341 us  sqnr 55.6 dB
  m=132   1.331x  11.828 us vs 15.746 us  sqnr 55.6 dB
  m=144   1.263x  12.785 us vs 16.143 us  sqnr 55.6 dB
  m=156   1.158x  14.094 us vs 16.327 us  sqnr 55.6 dB
  m=168   1.129x  14.863 us vs 16.783 us  sqnr 55.6 dB
  m=240   1.063x  19.160 us vs 20.371 us  sqnr 55.6 dB
  not listed: m=18 1.039x, m=60 1.049x, m=72 1.164x, m=84 1.144x, m=96 1.110x, m=108 1.098x, m=120 1.000x, m=180 0.997x, m=192 0.998x

## triton/mxfp8_linear_n5120_k2304 (down), 21 workloads, Forge 1.110x - 1.700x
  m=6     1.700x  3.981 us vs 6.769 us  sqnr 55.6 dB
  m=12    1.627x  4.174 us vs 6.790 us  sqnr 55.6 dB
  m=18    1.362x  4.364 us vs 5.946 us  sqnr 55.6 dB
  m=24    1.351x  4.415 us vs 5.964 us  sqnr 55.6 dB
  m=30    1.266x  4.753 us vs 6.016 us  sqnr 55.6 dB
  m=36    1.211x  5.235 us vs 6.340 us  sqnr 55.6 dB
  m=42    1.197x  5.353 us vs 6.410 us  sqnr 55.6 dB
  m=48    1.199x  5.452 us vs 6.538 us  sqnr 55.6 dB
  m=60    1.159x  5.763 us vs 6.680 us  sqnr 55.6 dB
  m=72    1.463x  6.150 us vs 8.997 us  sqnr 55.6 dB
  m=84    1.459x  6.207 us vs 9.056 us  sqnr 55.6 dB
  m=96    1.410x  6.397 us vs 9.021 us  sqnr 55.6 dB
  m=108   1.290x  7.342 us vs 9.473 us  sqnr 55.6 dB
  m=120   1.254x  7.601 us vs 9.536 us  sqnr 55.6 dB
  m=132   1.389x  6.721 us vs 9.335 us  sqnr 55.6 dB
  m=144   1.314x  6.886 us vs 9.050 us  sqnr 55.6 dB
  m=156   1.294x  7.242 us vs 9.369 us  sqnr 55.6 dB
  m=168   1.259x  7.474 us vs 9.412 us  sqnr 55.6 dB
  m=180   1.208x  7.834 us vs 9.463 us  sqnr 55.6 dB
  m=192   1.204x  7.918 us vs 9.533 us  sqnr 55.6 dB
  m=240   1.110x  10.104 us vs 11.213 us  sqnr 55.6 dB
```

</details>

### End to end

Not run yet (Not run). Required: >= 2% with `AKLR_DISABLE=mxfp8_linear@1.0` vs on, same everything else.

### Code

```text
$ python -m pytest tests -q                       # CPU, no sglang installed
1693 passed, 368 skipped in 61.76s
$ python -m pytest tests -q -k mxfp8_linear -rA
PASSED tests/core/contract/test_fastkey.py::TestFastKey::test_call_key_is_codec_key[mxfp8_linear@1.0-as_is]
PASSED tests/core/contract/test_schema.py::TestSchemaFile::test_schema_text_round_trips[mxfp8_linear@1.0]
$ python -m aklr validate --base upstream/main --validators audit
audit: checking 5 schemas ... passed, findings: 0
$ pre-commit run --files <changed files>          # ruff check / ruff format / tests layout and scope: passed
```

The route's parameters equal the target's in SGLang 0.5.23 @ `297e54fd` (names, kinds, defaults; read from the source,
as `test_hook.py` checks in CI's image). The reference matches a float64 computation at the small Point at 56.2 dB, and
gives the same result for e8m0 scales stored as uint8 (SGLang's storage) and as `float8_e8m0fnu`.

## Not run

- **GPU validation** (MI355X, in `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`, the image as shipped, as CI's `sglang-test` runs it):
  ```bash
  pip install --no-deps -e .
  python -m aklr validate --base origin/main --validators audit,bench --num-trials 3 \
      aklr/plugins/sglang/layers/mxfp8_linear/impls/triton/*/*.json
  ```
  Any workload under 1.05x against this baseline (aiter `285579b6`, not the kernel search's `581579ab`) is to be dropped
  from its file before review.
- **sglang-test** in the same image: `python -m pytest tests/plugins/sglang -q` (route parameter check against the
  installed SGLang; locally only by source read).
- **Workload export** on 0.5.23 (confirms the listed Points are the ones the decode engine calls):
  `AKLR_EXPORT=1 AKLR_EXPORT_DIR=<abs dir outside the checkout>` on the decode engine below, then
  `python -m aklr export --from <dir> --to <outside dir>`.
- **End to end** (>= 2%): DeepSeek-V4.1-Flash 2P1D PD on one MI355X node, AKLR on the decode engine only
  (D = TP4, `--enable-dp-attention --dp 4`, EP4, `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`,
  `--fp8-gemm-backend aiter`), AgentX `semianalysis_cc_traces_weka_062126`, concurrency giving 1-40 running requests per
  decode rank; metric TPOT p50 / interactivity and tok/s/GPU.
  ```bash
  # decode engine env, ops on (before the bot measurement commit the new schemas are not_measured:
  # point AKLR_MEASURED_DIR at the validate run's measured schemas)
  SGLANG_PLUGINS=aklr AKLR_SGLANG_PLUGIN=1 AKLR_AITER_PLUGIN=0 AKLR_TRACE=plugin AKLR_MEASURED_DIR=<validate out>
  # ops off: the same plus
  AKLR_DISABLE=mxfp8_linear@1.0
  # check: grep '\[aklr op\].*mxfp8_linear.*result=served' <decode log>
  ```
  That this PD configuration starts on the 0.5.23 image above is not checked (our PD runs used SGLang 1.0 nightly and
  the 0.5.23-line image `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`).

## Risk

Affects: SGLang 0.5.23 servers with `--fp8-gemm-backend aiter` on gfx950 (32 x 32 ue8m0 block-fp8 checkpoints, i.e.
DeepSeek-V4.1-Flash), every dense linear of that route at the 73 listed (n, k, m) Points; every other call pays the
route's Python check in eager mode (none in a CUDA-graph replay) and runs SGLang's path.
If wrong: wrong projections (bf16 SQNR is checked by validation at the listed Points), or slower than aiter where the
0.5.23 image's aiter differs from the kernel search's.
Undo: `AKLR_DISABLE=mxfp8_linear@1.0`; otherwise `git revert`.
