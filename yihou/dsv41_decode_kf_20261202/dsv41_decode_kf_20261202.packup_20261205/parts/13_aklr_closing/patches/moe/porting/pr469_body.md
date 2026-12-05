perf(sglang): DeepSeek-V4.1-Flash at TP4, mHC prefill ops, DSpark glue on SGLang's forward and sgl-amd-mono#221's monokernel pieces
## Why

DeepSeek-V4.1-Flash on SGLang at TP4 still leaves time on the table on both of its e2e paths. Without the
monokernel (concurrency 16 and above), the DSpark glue AKLR vendors with the monokernel (one-launch step
metadata, the fused greedy accept tail) and the verify-logits step that rides on it only engage under
`--enable-amd-monokernel`, so SGLang's own forward still all-gathers and casts the whole `[rows, vocab]`
logits every verify step, and SGLang keeps its own DSpark host-path folds off. At prefill rows the mHC
boundary and its sinkhorn coefficients run on SGLang's latency-bound kernels. With the monokernel
(concurrency 1 to 8), sgl-project/sgl-amd-mono#221's verify and draft pieces are not vendored yet, and every FULL index
layer's top-k takes ROCm's two-launch split path. This PR closes those gaps without touching SGLang.

## Scope

- **mHC boundary (`deepseek_v4_hc_boundary@1.0`, `_post@1.0`), three new Triton schemas**: the mixing dot as
  three bf16 MFMAs on a three-way bf16 split of `hc_fn` (each term the upper 16 bits of what the terms before it
  left, so the split is exact and never rounds a finite weight past bf16's range; each product is exact in the fp32
  accumulator, and `res_out` and `y` are the fp32 kernel's bit for bit); the boundary without a post at 160 slices (1-24 rows) and
  80 slices (30-16384 rows), the boundary with a post at 80 slices (60-16384 rows). The route now also takes the
  rows SGLang hands its gfx950 prefill kernel (1024 rows and up), and the baseline is SGLang's own regime
  choice (`_hc_boundary_partials` as SGLang calls it, no forced `prefill=False`).
- **New contract `deepseek_v4_hc_sinkhorn@1.0`** with a reference, a baseline and one Triton schema: the
  reduce of the boundary's split-K partials and the 4x4 sinkhorn, R rows a program. From 4096 rows the
  `around` route on `rmsnorm_with_sinkhorn` runs the op first and SGLang's launch then runs the norm alone;
  `hc_mix_reduce_sinkhorn_vec` launched alone is routed too. Decode rows keep SGLang's fused launch.
- **`dsv4_sort_quant_route`'s kernel**: every expert's padding tail in one masked store, the histogram only
  in the sorting and token CTAs, 16384-element `moe_buf` CTAs. Bitwise the same outputs; 48 / 192 / 288
  rows 8.3 / 14.7 / 16.6 -> 6.0 / 8.8 / 12.6 us (MI355X, CUDA graph).
- **`speculative/dsv41_glue.py` (new step)**: installs the DeepSeek-V4.1 glue (`monokernels/deepseek_v41/glue/`)
  and its prewarm when SGLang builds DeepSeek-V4.1-Flash, with or without the monokernel, and sets six of
  SGLang's own DeepSeek-V4.1 DSpark folds that SGLang keeps off by default (`SGLANG_OPT_DSV41_DSPARK_{POST_FOLD,
  PREPARE_INPUTS_ONCE,MID_FOLD,ONE_LAUNCH_COMMIT_STAGE,SKIP_PREFILLED_INPUTS}`, `SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH`;
  a value the server sets stays). `speculative/dspark_verify_logits.py` is now on by default. The speculative steps
  are now imported together with the layer routes, so `AKLR_AITER_PLUGIN=capture` with `AKLR_SGLANG_PLUGIN=0`
  installs only its capture hook (on main it also installed `dspark_step_logits`).
- **DeepSeek-V4.1 monokernel (vendored)**: sgl-project/sgl-amd-mono#221's items 3, 5, 6, 9 and 10 (the verify indexer's
  rows split across TP ranks, every Engram layer's rows in one gather, a fused draft tail, an index source's
  ratio-2 compressor in K1, Engram's wkv split over TP ranks, the draft's base logits from an MXFP8 lm_head
  copy), adapted to SGLang 0.5.23; six of its switches on by default, `INDEX_SPLIT` off. Items 1, 2 and 4 need
  SGLang hooks 0.5.23 does not have (sgl-project/sglang#53528, open). Plus an AKLR change: on a step whose every context fits the candidate
  span, a FULL index layer hands SGLang's top-k its scores cut to 16384 columns, so the one-block kernel
  serves it (6.7 -> 4.9 us a call at 6 rows, the same 512 indices a row). The PR also makes four fixes to sgl-project/sgl-amd-mono#221's
  code: a zero block of the MXFP8 lm_head copy no longer gets E8M0's NaN code; the fused draft tail's verdict now
  compares against SGLang's post and combine on random rows at the draft's build; the compressor's RoPE prefetch
  never takes a negative index; and `SGLANG_READS` no longer has duplicate keys. `VENDORED.md` lists each change.
- **No benchmark configuration and no unit test.** The e2e recipe is untouched.

## Tradeoffs

- The glue and the folds now run on every DeepSeek-V4.1-Flash server AKLR serves, not only under
  `--enable-amd-monokernel`. Each glue piece still compares itself with SGLang's at its first eager call on
  every rank and keeps SGLang's code where they differ; the folds are SGLang's own code paths. SGLang's
  `SGLANG_DSPARK_DEFER_CONTEXT_KV` and the draft-prep fork are left off: with them the decode graph capture fails.
- `DRAFT_HEAD_MXFP8` changes the draft's proposals only; the verify head, and so the output distribution,
  stays bf16. With real acceptance the whole PR leaves DSpark's accepted length where main has it (below).
- The top-k cut returns the same index set a row in another order; SGLang's top-k leaves rows unordered.
- sgl-project/sgl-amd-mono#221's `INDEX_SPLIT` is carried but stays off: at concurrency 1 a step has too few rows to split.
- `deepseek_v4_hc_sinkhorn@1.0`'s kernel sums the slices in fp32 and runs an fp32 sinkhorn, as SGLang's
  `hc_mix_reduce_sinkhorn_vec` does. Partials that cancel at 2^24, and a comb bias that underflows the fp32 softmax
  while `hc_eps = 0`, give results that differ from the float64 reference, and SGLang's results differ the same way. The
  contract keeps admitting them, since the limit belongs to fp32 and not to this kernel; the model passes
  `hc_eps = 1e-6`.

## Verification

**Environment**: head `6f47a64cc`, base `3e4ed9850`; MI355X (gfx950) x8, 4 GPUs served; image
`lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`
(SGLang 0.5.23 at `297e54fd`); ROCm 10.0.0 (HIP runtime 7.15.26333), torch 2.11.0+rocm10.0.0, Triton 3.8.0, FlyDSL 0.4.0, the image's
AITER at `285579b6211b0da30f35b91a890c29c823597cd1`.
**Gate overrides**: none.

### Contracts

```text
$ python -m aklr export check
rc=0
```

`deepseek_v4_hc_sinkhorn@1.0`'s workloads are the prefill rows of DeepSeek-V4.1-Flash's SGLang recipe at TP4
(8k prompts, chunked: 4096 to 16384 rows) where its route takes over; decode rows stay in SGLang's fused launch.
The boundary schemas carry the decode rows of #429's export (a DSpark verify step is `batch x 6` rows) and the
prefill chunk sizes.

### Declarations

| contract | reference states | baseline calls | upstream @ commit |
|---|---|---|---|
| `deepseek_v4_hc_sinkhorn@1.0` (new) | float64 throughout, rounded once to float32: `mix` and `sq` summed over the slices, `r = rsqrt(sq / k + rms_eps)`; `pre = sigmoid(mix[:4] r s0 + b[:4]) + hc_eps`, `post = 2 sigmoid(mix[4:8] r s1 + b[4:8])`; `comb` the row softmax of `mix[8:] r s2 + b[8:]` plus `hc_eps`, over its column sums (+ `hc_eps`), then `sinkhorn_iters - 1` row and column normalisations, each sum + `hc_eps` | `sglang.kernels.ops.layernorm.mhc_boundary_hip.hc_mix_reduce_sinkhorn_vec(...)`, the reduce + sinkhorn SGLang runs alone (`HcCoefficients.materialize`) and inside `rmsnorm_with_sinkhorn` | SGLang 0.5.23 @ `297e54fd` |
| `deepseek_v4_hc_boundary@1.0`, `_post@1.0` (baseline changed) | unchanged | `_hc_boundary_partials(...)` as SGLang calls it, no longer forced to `prefill=False`: SGLang's own regime choice, its gfx950 prefill kernel from 1024 rows where that kernel takes the call | SGLang 0.5.23 @ `297e54fd` |

### Kernels

| contract | schema | measured | accuracy (bound) | bench verdict: against | ratio | speedup over SGLang (written back) |
|---|---|---|---|---|---|---|
| `deepseek_v4_hc_boundary@1.0` | `n_slices160/3d043816` (Triton), 1-24 rows | 12/12 | 12/12 (the contract's bound) | the incumbent `n_slices160/61524978` | 1.23x - 1.31x | 1.35x - 1.50x |
| `deepseek_v4_hc_boundary@1.0` | `n_slices80/ead0f46e` (Triton), 30-16384 rows | 48/48 | 48/48 (the contract's bound) | SGLang, or the incumbent `n_slices80/f1833f25` where it serves | 1.34x - 1.65x | 1.34x - 1.66x |
| `deepseek_v4_hc_boundary_post@1.0` | `n_slices80/f36ff078` (Triton), 60-16384 rows | 43/43 | 43/43 (the contract's bound) | the incumbent `n_slices80/47041cc3`, or SGLang where none serves | 1.10x - 1.54x | 1.30x - 1.54x |
| `deepseek_v4_hc_sinkhorn@1.0` | `n_slices80/00c52625` (Triton), 4096-16384 rows | 5/5 | 5/5 (the contract's bound) | SGLang `hc_mix_reduce_sinkhorn_vec` | 1.53x - 2.00x | 1.53x - 2.88x |

The existing schemas of both boundary contracts were re-measured against the new baseline in the same run and
all passed (`n_slices160/61524978` 1.10x-1.14x, `n_slices80/f1833f25` 1.06x-1.16x, `_post n_slices160/f44be47e`
1.34x-1.51x, `_post n_slices80/47041cc3` 1.12x-1.34x). A fourth new schema (`_post` at 160 slices, 1-24 rows)
measured 0.95x against the incumbent and is not in this PR, and the 30-48 rows of `_post n_slices80` (1.04x
against the incumbent) are out of its file rather than left for CI to demote.

<details><summary>Validation log and per-workload times (new schemas)</summary>

```text
$ python -m aklr validate --base origin/main --validators audit,bench --num-trials 3 <the 8 schemas of both ops>
## AKLR validation: passed
head `b73a9eb5c855` · base `3e4ed9850885` · MI355X gfx950 ×4 · rocm 7.15.26333 · torch 2.11.0+rocm10.0.0 · flydsl 0.4.0

| validator | status | findings | elapsed seconds |
| --- | --- | --- | --- |
| audit | passed | 0 | 3.9 |
| bench | passed | 0 | 132.7 |

bench: workloads: 201, demoted: 0

## triton/deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices160/3d043816
  n_tokens=1          1.24x vs incumbent  0.0049 ms vs 0.0061 ms
  n_tokens=2          1.28x vs incumbent  0.0048 ms vs 0.0062 ms
  n_tokens=3          1.28x vs incumbent  0.0049 ms vs 0.0063 ms
  n_tokens=4          1.29x vs incumbent  0.0049 ms vs 0.0063 ms
  n_tokens=6          1.29x vs incumbent  0.0049 ms vs 0.0063 ms
  n_tokens=8          1.30x vs incumbent  0.0049 ms vs 0.0064 ms
  n_tokens=10         1.30x vs incumbent  0.0050 ms vs 0.0064 ms
  n_tokens=12         1.30x vs incumbent  0.0050 ms vs 0.0065 ms
  n_tokens=16         1.31x vs incumbent  0.0049 ms vs 0.0065 ms
  n_tokens=18         1.23x vs incumbent  0.0052 ms vs 0.0063 ms
  n_tokens=20         1.24x vs incumbent  0.0051 ms vs 0.0064 ms
  n_tokens=24         1.26x vs incumbent  0.0052 ms vs 0.0065 ms

## triton/deepseek_v4_hc_boundary_hc_mult4_hidden_size5120_n_mix24_n_slices80/ead0f46e
  n_tokens=30         1.42x vs baseline   0.0051 ms vs 0.0073 ms
  n_tokens=32         1.44x vs baseline   0.0050 ms vs 0.0071 ms
  n_tokens=36         1.38x vs baseline   0.0052 ms vs 0.0072 ms
  n_tokens=42         1.37x vs baseline   0.0053 ms vs 0.0073 ms
  n_tokens=48         1.42x vs baseline   0.0051 ms vs 0.0072 ms
  n_tokens=60         1.37x vs baseline   0.0058 ms vs 0.0080 ms
  n_tokens=64         1.40x vs baseline   0.0055 ms vs 0.0077 ms
  n_tokens=72         1.35x vs baseline   0.0060 ms vs 0.0080 ms
  n_tokens=84         1.34x vs baseline   0.0061 ms vs 0.0081 ms
  n_tokens=96         1.36x vs incumbent  0.0059 ms vs 0.0080 ms
  n_tokens=108        1.34x vs baseline   0.0067 ms vs 0.0090 ms
  n_tokens=120        1.36x vs baseline   0.0068 ms vs 0.0092 ms
  n_tokens=128        1.38x vs incumbent  0.0066 ms vs 0.0091 ms
  n_tokens=132        1.37x vs baseline   0.0068 ms vs 0.0093 ms
  n_tokens=144        1.37x vs baseline   0.0066 ms vs 0.0090 ms
  n_tokens=156        1.38x vs baseline   0.0071 ms vs 0.0098 ms
  n_tokens=160        1.40x vs incumbent  0.0068 ms vs 0.0096 ms
  n_tokens=168        1.37x vs baseline   0.0071 ms vs 0.0099 ms
  n_tokens=180        1.38x vs baseline   0.0073 ms vs 0.0100 ms
  n_tokens=192        1.40x vs incumbent  0.0070 ms vs 0.0098 ms
  n_tokens=193        1.44x vs incumbent  0.0075 ms vs 0.0107 ms
  n_tokens=224        1.45x vs incumbent  0.0074 ms vs 0.0107 ms
  n_tokens=240        1.45x vs incumbent  0.0075 ms vs 0.0108 ms
  n_tokens=256        1.41x vs incumbent  0.0078 ms vs 0.0110 ms
  n_tokens=264        1.49x vs baseline   0.0086 ms vs 0.0128 ms
  n_tokens=288        1.50x vs baseline   0.0085 ms vs 0.0127 ms
  n_tokens=312        1.46x vs incumbent  0.0093 ms vs 0.0135 ms
  n_tokens=320        1.47x vs incumbent  0.0090 ms vs 0.0132 ms
  n_tokens=336        1.45x vs incumbent  0.0092 ms vs 0.0134 ms
  n_tokens=360        1.52x vs baseline   0.0099 ms vs 0.0151 ms
  n_tokens=384        1.51x vs baseline   0.0099 ms vs 0.0150 ms
  n_tokens=432        1.40x vs incumbent  0.0119 ms vs 0.0166 ms
  n_tokens=448        1.40x vs incumbent  0.0120 ms vs 0.0168 ms
  n_tokens=480        1.45x vs incumbent  0.0126 ms vs 0.0182 ms
  n_tokens=512        1.54x vs baseline   0.0131 ms vs 0.0201 ms
  n_tokens=528        1.47x vs incumbent  0.0132 ms vs 0.0195 ms
  n_tokens=576        1.46x vs incumbent  0.0137 ms vs 0.0200 ms
  n_tokens=624        1.47x vs incumbent  0.0143 ms vs 0.0210 ms
  n_tokens=640        1.47x vs incumbent  0.0145 ms vs 0.0212 ms
  n_tokens=672        1.48x vs incumbent  0.0151 ms vs 0.0223 ms
  n_tokens=720        1.48x vs incumbent  0.0160 ms vs 0.0238 ms
  n_tokens=768        1.47x vs incumbent  0.0168 ms vs 0.0247 ms
  n_tokens=1024       1.48x vs incumbent  0.0208 ms vs 0.0307 ms
  n_tokens=2048       1.61x vs baseline   0.0364 ms vs 0.0586 ms
  n_tokens=4096       1.62x vs baseline   0.0687 ms vs 0.1110 ms
  n_tokens=8192       1.50x vs incumbent  0.1312 ms vs 0.1964 ms
  n_tokens=12288      1.65x vs baseline   0.1923 ms vs 0.3183 ms
  n_tokens=16384      1.49x vs incumbent  0.2595 ms vs 0.3841 ms

## triton/deepseek_v4_hc_boundary_post_hc_mult4_hidden_size5120_n_mix24_n_slices80/f36ff078
  n_tokens=60         1.13x vs incumbent  0.0076 ms vs 0.0086 ms
  n_tokens=64         1.13x vs incumbent  0.0074 ms vs 0.0083 ms
  n_tokens=72         1.13x vs incumbent  0.0078 ms vs 0.0088 ms
  n_tokens=84         1.12x vs incumbent  0.0080 ms vs 0.0089 ms
  n_tokens=96         1.12x vs incumbent  0.0078 ms vs 0.0088 ms
  n_tokens=108        1.17x vs incumbent  0.0090 ms vs 0.0105 ms
  n_tokens=120        1.18x vs incumbent  0.0092 ms vs 0.0109 ms
  n_tokens=128        1.19x vs incumbent  0.0091 ms vs 0.0108 ms
  n_tokens=132        1.17x vs incumbent  0.0093 ms vs 0.0109 ms
  n_tokens=144        1.18x vs incumbent  0.0092 ms vs 0.0109 ms
  n_tokens=156        1.17x vs incumbent  0.0098 ms vs 0.0115 ms
  n_tokens=160        1.18x vs incumbent  0.0096 ms vs 0.0114 ms
  n_tokens=168        1.16x vs incumbent  0.0101 ms vs 0.0117 ms
  n_tokens=180        1.16x vs incumbent  0.0102 ms vs 0.0119 ms
  n_tokens=192        1.17x vs incumbent  0.0101 ms vs 0.0118 ms
  n_tokens=193        1.16x vs incumbent  0.0108 ms vs 0.0126 ms
  n_tokens=224        1.16x vs incumbent  0.0111 ms vs 0.0128 ms
  n_tokens=240        1.15x vs incumbent  0.0114 ms vs 0.0131 ms
  n_tokens=256        1.16x vs incumbent  0.0120 ms vs 0.0138 ms
  n_tokens=264        1.15x vs incumbent  0.0122 ms vs 0.0140 ms
  n_tokens=288        1.16x vs incumbent  0.0123 ms vs 0.0142 ms
  n_tokens=312        1.10x vs incumbent  0.0158 ms vs 0.0174 ms
  n_tokens=320        1.10x vs incumbent  0.0157 ms vs 0.0173 ms
  n_tokens=336        1.10x vs incumbent  0.0160 ms vs 0.0176 ms
  n_tokens=360        1.13x vs incumbent  0.0171 ms vs 0.0193 ms
  n_tokens=384        1.14x vs incumbent  0.0172 ms vs 0.0195 ms
  n_tokens=432        1.13x vs incumbent  0.0182 ms vs 0.0205 ms
  n_tokens=448        1.13x vs incumbent  0.0185 ms vs 0.0208 ms
  n_tokens=480        1.15x vs incumbent  0.0190 ms vs 0.0218 ms
  n_tokens=512        1.15x vs incumbent  0.0199 ms vs 0.0230 ms
  n_tokens=528        1.14x vs incumbent  0.0204 ms vs 0.0233 ms
  n_tokens=576        1.14x vs incumbent  0.0213 ms vs 0.0242 ms
  n_tokens=624        1.12x vs incumbent  0.0231 ms vs 0.0260 ms
  n_tokens=640        1.12x vs incumbent  0.0236 ms vs 0.0263 ms
  n_tokens=672        1.13x vs incumbent  0.0246 ms vs 0.0277 ms
  n_tokens=720        1.13x vs incumbent  0.0257 ms vs 0.0291 ms
  n_tokens=768        1.14x vs incumbent  0.0265 ms vs 0.0301 ms
  n_tokens=1024       1.13x vs incumbent  0.0335 ms vs 0.0376 ms
  n_tokens=2048       1.54x vs baseline   0.0586 ms vs 0.0899 ms
  n_tokens=4096       1.46x vs baseline   0.1094 ms vs 0.1599 ms
  n_tokens=8192       1.15x vs incumbent  0.2146 ms vs 0.2445 ms
  n_tokens=12288      1.40x vs baseline   0.3183 ms vs 0.4458 ms
  n_tokens=16384      1.14x vs incumbent  0.4228 ms vs 0.4811 ms

## triton/deepseek_v4_hc_sinkhorn_hc_mult4_n_mix24_n_slices80/00c52625
  n_tokens=4096       1.53x vs baseline   0.0225 ms vs 0.0343 ms
  n_tokens=6144       2.00x vs baseline   0.0235 ms vs 0.0485 ms
  n_tokens=8192       2.00x vs baseline   0.0243 ms vs 0.0622 ms
  n_tokens=12288      2.00x vs baseline   0.0375 ms vs 0.0885 ms
  n_tokens=16384      2.00x vs baseline   0.0397 ms vs 0.1146 ms
```

</details>

### End to end

CI's e2e perf case `dsv41flash-fp4-tp4` on SGLang (`benchmarks/perf/e2e_perf`, the recipe as committed), replayed
by hand on one node: one server per mode sweeping concurrency 1, 2, 8, 16 and 48 with InferenceX's `bench_serving`
at the e2e client's arguments (8192 in / 1024 out, random range ratio 1.0, `max(10 x C, 300)` prompts, `2 x C`
warm-ups, seed `C`), DSpark at the recipe's simulated AL 4.07. Every AKLR-on column adds `--enable-amd-monokernel`
to the recipe's command; the monokernel serves batch 1 to 8 (concurrency 8 and below). All columns ran on one node
(`crsuse2-m2m-v3-118`), two sweeps at a time on its two halves (GPUs 0-3 and 4-7).

- **This PR**: head `6f47a64cc` with the new schemas' measurements as the validation above writes them back. The
  schemas are committed unmeasured (the audit leaves measurements to the bot), and dispatch serves only workloads
  stored at `AKLR_MIN_SPEEDUP`, so this is the state after the bot's measurement commit.
- **This PR, its ops off** (`docs/acceptance_criteria.md`): the same head with the new schemas unmeasured (as
  committed, so main's boundary schemas serve) and every switch this PR adds or turns on set off:
  `AKLR_DISABLE=deepseek_v4_hc_sinkhorn@1.0 AKLR_SGLANG_DSV41_GLUE=0 AKLR_SGLANG_DSV41_DSPARK_FOLDS=0
  AKLR_SGLANG_DSPARK_VERIFY_LOGITS=0` and `SGLANG_AMD_MONO_DSV41_{FUSED_COMPRESSOR,IW_SPLIT,ENGRAM_SPLIT,ENGRAM_ONE,
  DRAFT_TAIL,DRAFT_HEAD_MXFP8}=0`. Three changes have no switch and stay on in both columns: the sort + quant
  kernel (bitwise the same output), the top-k width cut (the same indices), and the boundary route taking prefill
  rows (with main's schemas there). Together they are the gap between this column and main.
- **main**: the PR's base `3e4ed985`. **AKLR off**: the sweep's disabled mode
  (`AKLR_DISABLE=1 AKLR_SGLANG_PLUGIN=0 AKLR_AITER_PLUGIN=0`, no monokernel).

"This PR", its ops off and main are the means of two sweeps, one on each half; AKLR off is one sweep on GPUs 4-7.

Throughput per GPU (tok/s):

| concurrency | AKLR off | main `3e4ed985` | this PR, its ops off | this PR | **vs its ops off** | vs main | vs AKLR off |
|---|---|---|---|---|---|---|---|
| 1 | 1241.0 | 2035.4 | 2046.6 | **2102.2** | **+2.7%** | +3.3% | +69.4% |
| 2 | 2084.6 | 3113.2 | 3147.6 | **3175.9** | **+0.9%** | +2.0% | +52.3% |
| 8 | 5378.5 | 6662.9 | 6726.2 | **6760.2** | **+0.5%** | +1.5% | +25.7% |
| 16 | 7684.6 | 8183.7 | 8253.2 | **8451.0** | **+2.4%** | +3.3% | +10.0% |
| 48 | 11353.7 | 11821.3 | 11892.1 | **12270.6** | **+3.2%** | +3.8% | +8.1% |

P90 interactivity (1000 / P90 TPOT, tok/s/user):

| concurrency | AKLR off | main `3e4ed985` | this PR, its ops off | this PR | **vs its ops off** | vs main | vs AKLR off |
|---|---|---|---|---|---|---|---|
| 1 | 584.8 | 999.9 | 1003.9 | **1030.0** | **+2.6%** | +3.0% | +76.1% |
| 2 | 505.2 | 795.5 | 803.5 | **808.5** | **+0.6%** | +1.6% | +60.0% |
| 8 | 324.4 | 409.7 | 411.9 | **417.9** | **+1.4%** | +2.0% | +28.8% |
| 16 | 232.9 | 249.5 | 252.3 | **258.3** | **+2.4%** | +3.5% | +10.9% |
| 48 | 113.4 | 118.4 | 119.2 | **123.0** | **+3.1%** | +3.9% | +8.5% |

**This PR against its own ops off**, all else the same, gains **+2.7% / +2.6%** (throughput / P90 interactivity) at
concurrency 1, **+2.4% / +2.4%** at 16 and **+3.2% / +3.1%** at 48. At 2 and 8 the gain is +0.9% / +0.6% and
+0.5% / +1.4%, within run-to-run noise there: the two sweeps of a cell at 2 and 8 differ by up to 1.8% (this PR at
concurrency 8: 6819.7 and 6700.7 tok/s/GPU), against under 0.9% at 1, 16 and 48. Every point completed all of its requests. At concurrency
16 and 48 the gain is the glue, the folds, the verify logits on shards and the mHC kernels; at 1 it is mostly
sgl-project/sgl-amd-mono#221's pieces and the folds. The gap of the ops-off column over main (+0.3% to +1.3%) is the
three changes that have no switch.

<details><summary>Commands</summary>

```bash
# server, one a column; AKLR off: AKLR_DISABLE=1 AKLR_SGLANG_PLUGIN=0 AKLR_AITER_PLUGIN=0 and no --enable-amd-monokernel
# AKLR on: AKLR_DISABLE=0 AKLR_SGLANG_PLUGIN=1 AKLR_AITER_PLUGIN=1
# this PR, its ops off, adds: AKLR_DISABLE=deepseek_v4_hc_sinkhorn@1.0 AKLR_SGLANG_DSV41_GLUE=0 \
#   AKLR_SGLANG_DSV41_DSPARK_FOLDS=0 AKLR_SGLANG_DSPARK_VERIFY_LOGITS=0 SGLANG_AMD_MONO_DSV41_FUSED_COMPRESSOR=0 \
#   SGLANG_AMD_MONO_DSV41_IW_SPLIT=0 SGLANG_AMD_MONO_DSV41_ENGRAM_SPLIT=0 SGLANG_AMD_MONO_DSV41_ENGRAM_ONE=0 \
#   SGLANG_AMD_MONO_DSV41_DRAFT_TAIL=0 SGLANG_AMD_MONO_DSV41_DRAFT_HEAD_MXFP8=0
SGLANG_PLUGINS=aklr SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank \
SGLANG_USE_ROCM700A=0 TORCH_BLAS_PREFER_HIPBLASLT=1 SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL=true \
SGLANG_OPT_HIP_FLYDSL_MXFP8=1 SGLANG_HIP_FP4_INDEXER_ROWGROUP=1 SGLANG_HIP_DSV41_INDEX_K_PAGE8=1 \
SGLANG_SIMULATE_ACC_LEN=4.07 SGLANG_SIMULATE_ACC_METHOD=match-expected \
SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token HF_HUB_OFFLINE=1 \
sglang serve [--enable-amd-monokernel] --trust-remote-code --model-path <DeepSeek-V4.1-Flash> \
  --served-model-name deepseek-ai/DeepSeek-V4.1-Flash --tp 4 --ep-size 1 --mem-fraction-static 0.85 \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --enforce-shared-experts-fusion \
  --fp8-gemm-backend aiter --enable-decoder-swa-bounded-replay --cuda-graph-max-bs-decode 128 \
  --max-running-requests 128 --cuda-graph-backend-prefill disabled --disable-radix-cache \
  --watchdog-timeout 3600 --host 127.0.0.1 --port 30000

# client, C in 1 2 8 16 48 against the same server
python3 -m infx.bench_serving.benchmark_serving --backend vllm --base-url http://127.0.0.1:30000 \
  --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer <DeepSeek-V4.1-Flash> --trust-remote-code \
  --dataset-name random --random-input-len 8192 --random-output-len 1024 --random-range-ratio 1.0 \
  --seed $C --num-prompts $(( 10 * C > 300 ? 10 * C : 300 )) --max-concurrency $C --request-rate inf \
  --ignore-eos --num-warmups $((2 * C)) --percentile-metrics ttft,tpot,itl,e2el
```

</details>

### Accuracy

GSM8K 5-shot over all 1319 questions, greedy: InferenceX's eval (`infx/evals/gsm8k.yaml` through lm-eval at its
pinned `b315ef3b`, `local-chat-completions` with the chat template), served with `--enable-amd-monokernel` and
without `SGLANG_SIMULATE_ACC_*`, which fabricate draft tokens. Each server ran it twice: at 8 concurrent requests,
where the monokernel decodes, and at 64, where SGLang's forward does (with this PR's glue, folds and mHC kernels).

| server | 8 concurrent: strict-match / flexible-extract | 64 concurrent: strict-match / flexible-extract |
|---|---|---|
| this PR, head `6f47a64cc` (new schemas measured, as above) | **0.9704 / 0.9704** | **0.9712 / 0.9704** |
| main `3e4ed985` | 0.9697 / 0.9689 | 0.9689 / 0.9682 |

All are above the 0.91 floor that `infx/evals/thresholds.yaml` sets for `dsv4`. The largest difference is 3 of 1319
questions, within the ±0.0047 standard error. A needle-in-a-haystack check (24 needles in 8k-token contexts) passed
24/24 on both. The PR server logs every DSV4.1 glue piece's verdict as `one launch` on all four ranks, including the
draft tail's, which is now made on random rows when the draft is built.

DSpark's real accepted length on the same servers (the first 200 GSM8K test questions through `/generate`, greedy,
`sum(completion_tokens) / sum(spec_verify_ct)`): this PR **3.876** / main 3.873 at concurrency 1 (the monokernel), and
3.860 / 3.838 at 32 (SGLang's forward). main's scores and accepted lengths come from the same eval run on this PR's
first revision, with the same image and code.

### Code

`pytest tests/plugins/sglang tests/plugins/aiter tests/benchmarks tests/core tests/plugins/vllm`: **1556 passed, 295
skipped** (on the head, in the image above, 4 GPUs). This PR adds no unit test; the two test files it touches adapt
existing tests: `tests/plugins/sglang/cases.py` gives the new contract the small Point
`test_every_contract_has_an_op_case` requires, and `tests/plugins/sglang/test_hook.py` declares the speculative
steps at collection as the plugin now does inside `register()`. `scripts/lint/check_lint_scripts.py`,
`check_no_comments.py`, `check_tests_layout.py` and `check_tests_scope.py`: all OK. `ruff check` and
`ruff format --check`: clean (the vendored monokernel directories excluded as `pyproject.toml` records).

CI's `aiter-test`, `sglang-test` and `vllm-test` on this head: **pending** (the `ci:gpu` label is on):
[run 47043734310](https://github.com/AMD-AGI/AKLR/actions/runs/47043734310). (The first revision's run waited in the SaFE
queue on a user quota and was cancelled before its GPU jobs started.)

## Not run

- CI's `ci:gpu` jobs on this head (`aiter-test`, `sglang-test`, `vllm-test`): pending when this was written. The kernel table above is a
  local `aklr validate` on MI355X x4 in the stack's SGLang image (the image's AITER, not `stack.json`'s `a6c759b1`);
  the baselines of all four schemas are SGLang's own kernels, which that AITER pin does not move.
- The monokernel's vendored launches, the glue and `dsv4_sort_quant_route` have no schema, so `aklr validate` cannot
  bench them; the end-to-end rows and the GSM8K scores are their evidence.
- TP2, other DeepSeek-V4 configs, and vLLM: not measured. The glue, the folds and the monokernel changes are gated to
  DeepSeek-V4.1-Flash on SGLang 0.5.23; the mHC ops hold for any DeepSeek-V4 boundary their contracts admit, measured
  here at hidden 5120 only.
- `INDEX_SPLIT` (carried, off) and the per-switch value of each sgl-project/sgl-amd-mono#221 item: not measured on their own here;
  the switch-by-switch A/B was done while porting, at concurrency 1 only.
- The three changes that have no switch (the sort + quant kernel, the top-k width cut, the boundary route on prefill
  rows) are not measured one at a time. Together they are the ops-off column's +0.3% to +1.3% over main.
- The e2e recipe passes no `--enable-amd-monokernel`, so CI's own AKLR-on point measures the SGLang-forward half of
  this PR (concurrency 16 and 48 rows above) and not the monokernel half; adding the flag to the recipe is a code
  owner's call and is not in this PR.

## Risk

Affects: DeepSeek-V4.1-Flash on SGLang 0.5.23 with AKLR on, at every concurrency (the glue, the six DSpark folds,
the verify logits on vocabulary shards) and under `--enable-amd-monokernel` (the vendored sgl-project/sgl-amd-mono#221 pieces, the top-k
width); every DeepSeek-V4 mHC boundary on HIP at 1-24 and 30-16384 rows, and its sinkhorn coefficients from 4096
rows; the MoE sort + quant at up to 288 rows.

If wrong: wrong tokens (a glue piece, a fold, a kernel), which GSM8K over 1319 questions on both paths and the needle
check would show; a start-up failure (a glue piece or a capture that does not build), which every piece guards by
falling back to SGLang's code and logging why; or a slower step, which the e2e rows bound.

Undo: `AKLR_SGLANG_DSV41_GLUE=0`, `AKLR_SGLANG_DSV41_DSPARK_FOLDS=0`, `AKLR_SGLANG_DSPARK_VERIFY_LOGITS=0`,
`AKLR_DSV4_SORT_QUANT=0`, `AKLR_DISABLE=deepseek_v4_hc_sinkhorn@1.0` (or the boundary contracts), and
`SGLANG_AMD_MONO_DSV41_{FUSED_COMPRESSOR,IW_SPLIT,ENGRAM_SPLIT,ENGRAM_ONE,DRAFT_TAIL,DRAFT_HEAD_MXFP8}=0` turn each
piece off; otherwise `git revert`. No schema or measurement version changes.

