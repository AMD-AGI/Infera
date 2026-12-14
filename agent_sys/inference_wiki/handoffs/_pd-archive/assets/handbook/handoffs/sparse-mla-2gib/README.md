# Triton sparse MLA slow path when the KV pool tensor > 2 GiB

## Purpose

This node records one kernel-level finding on the prefill leg: the DSA sparse-MLA prefill kernel (an SGLang Triton
kernel, `_sparse_mla_fwd_split_dim_kernel`, reached through `triton_sparse_mla_fwd`) runs about 38 % slower when the
KV pool tensor it reads from is larger than 2 GiB, even though it gathers exactly the same rows. In production the
per-layer KV pool of one prefill rank is about 6.2 GB, so production runs on the slow path (inference from the pool
size plus the teammate's trace, which shows 5.2 ms per layer for this kernel, the slow-path microbench number). In
the teammate's earlier (2026-10-23) prefill trace this one kernel was about 44 % of prefill GPU compute
(second-hand), which is why it was worth a microbenchmark campaign.

When it applies: a gather-heavy attention / indexer kernel compiled by Triton on AMD GPUs whose KV (or index) pool
is one tensor larger than 2^31 bytes, and that kernel is a large share of the step. Quick check for a new model:
per-layer pool bytes = device pool tokens per rank x KV bytes per token per layer; if it is > 2^31 (2.147 GB), the
kernel is exposed.

Transferability: **[arch:DSA]** for the kernel and the numbers (sparse attention over a top-k index into a large
latent-KV pool, MLA-style 576 B rows), and **[specific: Triton AMD backend / ROCm]** for the cause. The general lesson
is **[agnostic]**: on AMD Triton, any operand tensor above 2^31 bytes can silently lose the buffer-load code path, so
any gather-heavy kernel (paged attention, sparse attention, indexer logits over a pool) is exposed when the pool is
one big tensor.

All measurements are a teammate's single-GPU microbenchmarks (2026-10-27); the raw result files were read for this
handoff and every number below is copied from them. The cause (the 2^31-byte rule in the Triton AMD compiler) is the
teammate's code read of Triton 3.7.0; it was not re-read for this knowledge base. No end-to-end run was made and no
fix was implemented: status **open**.

Takeaway for a new model: before tuning a hot gather kernel, microbenchmark it at the production pool size (not a
test tensor that holds only the requests' tokens) and with a correctness column. If the time jumps when the pool
crosses 2 GiB, the slow path is the address space, not the tile config: on GLM-5.2 no config sweep recovered it. The fix
has to keep every launch's operand under 2 GiB (per-segment launches plus a log-sum-exp combine) or use a non-Triton
kernel with structured 32-bit buffer addressing.

## Tree position

- Parent handoff: `kernels` — Kernels and kernel configs.
- Ancestors: `kernels` -> `root` (PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: none.
- Sub-items covered inline (all from the same microbenchmark campaign): microbench setup; config sweep of the
  existing kernel; pool-size dependence (the 2 GiB cliff); chunked-view workaround; tile-base (sorted indices,
  scalar base) workaround; the remaining fix options and their estimated value.
- Cross-links: `related -> prefill-step-anatomy` (where prefill time goes; the sparse MLA is one of the big shares
  of the prefill step and the trace's 5.2 ms per layer is this slow path).

## How to run

Knobs: there is no serving flag for this lever. What you control is the microbenchmark shape and the pool size; the
fix is a kernel change. For the production kernel the relevant facts are:

- `triton_sparse_mla_fwd` takes a gfx950 FP8-tuned path only for 8 or 16 heads per rank (teammate code read; also
  re-read for this knowledge base in one SGLang v0.5.22 overlay source: the gate tests `H in (8, 16)`). GLM-5.2 at TP1 prefill has 64 heads per rank and falls to the single-pass split-dim
  kernel, whose FP8 autotune space is `BLOCK_N` in {32, 64}, `num_warps` in {1, 2, 4}, `num_stages` in {1, 2}
  (same overlay source: config list BLOCK_N {16, 32, 64} x warps {1, 2, 4} x stages {1, 2, 3}, FP8 pruning keeps
  BLOCK_N {32, 64} and stages {1, 2}).
- The Triton AMD backend adds `tt.pointer_range=32` (buffer loads with 32-bit offsets) only to pointer arguments whose
  storage, or `ptr_range()`, is <= 2^31 - 1 bytes (teammate code read: Triton 3.7.0
  `triton/backends/amd/compiler.py` lines 189-216). Larger tensors get 64-bit global loads.

Procedure (`items/command` holds the commands; `items/code/bench_sparse_mla.py` is the benchmark). The steps are
guidance, not a checklist to complete; skip what your analysis already answers.

0. Analysis first (no GPU): do the quick check from Purpose (pool bytes per layer vs 2^31; if every pool tensor
   is below it, this lever does not apply), then the code / trace reads listed under "Before a GPU run" in
   `## Open directions`. Run the microbenchmark only if they leave the slow path plausible and the kernel's share of
   the prefill step large enough to matter.
1. Write down the production shape of the kernel: tokens per prefill chunk, heads per rank, top-k, KV row bytes,
   context per request, requests per chunk, and the per-layer pool tensor size (`pool tokens x row bytes`).
   GLM-5.2: 8192 tokens, 64 heads, top-k 2048, 576 B FP8 rows, 4 requests x 131,072 context, 10.74 M-token pool per
   PP rank, so 6.2 GB per layer; 2 GiB holds only about 3.73 M tokens.
2. Run the benchmark with the pool equal to just the requests' tokens (`--pool-gb 0`), then at sizes either side of
   2 GiB (1.9 and 2.3 GB here), then at the production size and at a very large size. Keep the indices identical;
   vary `--scatter-run` (1 = fully random placement, 64, 8192, 0 = contiguous) and `--mode uniform|overlap` to
   separate locality from size.
3. Read: `prod` ms, effective TB/s (gathered bytes per call / time), the autotune pick, and for every variant
   `x` (prod time / variant time, > 1 is faster), `max|diff|` and the share of elements more than 2 % off.
4. If the time steps at 2 GiB and not with locality, a quick sweep of the kernel's tile space (`single/*`,
   head-blocked `fused/*`, `splitk/*`) at both pool sizes is a cheap way to confirm no config recovers it; on
   GLM-5.2 none did, so a smaller sweep is usually enough.
5. Then try a fix, and judge it at the production pool size against `prod` at the same size.

Decision rule (correctness is the hard part): a variant with a nonzero `>2%` share is numerically wrong and is not
usable, whatever its speed. A correct kernel change is worth keeping when it beats `prod` at the production pool
size and then shows up end to end on the scored benchmark (a kernel win does not guarantee an e2e win; see
`prefill-step-anatomy`: the prefill GPU was only ~54 % busy).

## Result

Microbenchmark shape (all rows): seq 8192, H 64, top-k 2048, 4 requests, context 131,072, 9.7 GB of KV gathered per
call, single MI355X GPU, Triton 3.7.0. `prod` = the production autotuned call. "0.3 GB" = pool holding only the
requests' tokens. Date of all runs: 2026-10-27. Evidence class: experiment (teammate), raw logs read.

### Pool-size dependence (the finding)

| pool tensor | index mode / scatter-run | prod ms | TB/s | autotune pick | status |
|---|---|---|---|---|---|
| 0.3 GB | overlap 0.7 / contiguous | 3.710 | 2.60 | BLOCK_N 64, 4 warps, 2 stages | reference |
| 1.9 GB | overlap 0.7 / contiguous | 3.711 | 2.60 | BLOCK_N 64 | fast |
| 2.3 GB | overlap 0.7 / contiguous | 5.120 | 1.89 | BLOCK_N 32 | slow (+38 % vs 1.9 GB) |
| 6.2 GB (production per-layer size) | overlap 0.7 / 1 | 5.119 | 1.89 | BLOCK_N 32 | slow (+38 % vs 0.3 GB) |
| 6.2 GB | uniform / 64 | 5.152 | 1.88 | BLOCK_N 32 | slow |
| 90 GB | overlap 0.7 / contiguous | 5.115 | 1.89 | BLOCK_N 32 | slow |
| 90 GB | overlap 0.7 / 1 (fully random) | 5.203 | 1.86 | BLOCK_N 32 | slow |
| 90 GB | overlap 0.7 / 64 | 5.154 | 1.87 | BLOCK_N 32 | slow |
| 90 GB | overlap 0.7 / 8192 | 5.122 | 1.89 | BLOCK_N 32 | slow |
| 90 GB | uniform / 1 | 5.239 | 1.84 | BLOCK_N 32 | slow |

The step is between 1.9 GB and 2.3 GB and does not move with placement (contiguous to fully random: 5.115 -> 5.203
ms) or index mode. The autotuner switches from `BLOCK_N` 64 to 32 when the pool crosses the line. At 90 GB the
quick sweep's best config was `single/32,4,2` 5.241 ms (x0.99): nothing recovers the small-pool time.

The teammate's trace of the production prefill (steady state of a 2026-10-23 trace) showed 5.2 ms per layer for
this kernel, matching the slow-path number (teammate statement, trace not re-read here).

### Config sweep at the small pool (the existing kernel is already at its optimum)

| variant (BLOCK / warps / stages) | ms | x vs prod | correctness | note |
|---|---|---|---|---|
| prod (autotune: BLOCK_N 64, 4 warps, 2 stages) | 3.728 | 1.00 | reference | overlap 0.7 |
| single/64,4,2 (best single of 24) | 3.723 | 1.00 | ok | same config as autotune |
| fused/64,64,4,3 (best head-blocked of 81) | 3.812 | 0.98 | ok | |
| fused/32,32,2,3 | 3.836 | 0.97 | ok | |
| fused/64,32,4,3 | 3.860 | 0.97 | ok | |
| fused-i32/32,64,4,3 (best of 3 int32-page) | 4.819 | 0.77 | ok | |
| splitk/1, splitk/2 (TP4/TP8 path, BLOCK_H 16) | 6.760, 7.952 | 0.55, 0.47 | ok / 5.85e-07 off | |
| fused/16,128,8,2 | 229.281 | 0.02 | ok | pathological |
| fused/64,128,8,3 | 127.746 | 0.03 | ok | pathological |
| single/16,4,2 | 5.148 | 0.72 | **wrong**: max diff 0.0243, 23.6 % elements > 2 % off | |
| single/16,8,2 | 5.416 | 0.69 | **wrong**: 0.0093, 6.96 % > 2 % off | |
| fused/16,128,8,3 | 64.826 | 0.06 | **wrong**: 0.0288, 0.565 % > 2 % off | |
| uniform mode: prod / best single/64,4,2 | 3.738 / 3.919 | 1.00 / 0.95 | ok | |

Status: rejected (no config beats autotune; best -0.1 %, inside timing noise). The teammate notes that the
production FP8 config pruning already excludes the two wrong `BLOCK_N` 16 configs.

### Workarounds tried inside Triton (both rejected)

| variant | pool | ms | reference (prod, same pool) | correctness | status |
|---|---|---|---|---|---|
| chunked/32,4,2 (3 views of <= 2 GB, masked buffer load per view, OR-ed) | 6.2 GB | 5.977 | 5.119 | ok | rejected (+17 %) |
| chunked/64,4,2 | 6.2 GB | 12.297 | 5.119 (single/64,4,2: 5.688) | ok | rejected |
| chunked/64,8,2 | 6.2 GB | 21.164 | single/64,8,2: 25.483 | ok | faster than its own single config, far slower than prod |
| chunked/64,4,2 (1 view) | 0.3 GB | 3.788 | 3.707 (single/64,4,2: 3.738) | ok | equal to the original kernel |
| chunked, any config | 90 GB | failed | 5.205 | - | "KV pool of 156250000 rows needs 42 views > 4" |
| torch.sort(idx, -1) (needed by tile-base) | 6.2 GB | 0.303 | - | - | cost to add |
| tilebase/32,4,2 (sorted indices, scalar base per tile, 2 GB range claimed) | 6.2 GB | 5.222 | 5.124 | **wrong**: max diff 0.2764, 100 % elements off | rejected |
| tilebase/64,4,2 (claimed) | 6.2 GB | 5.612 | 5.124 | **wrong**: 0.2764, 100 % | rejected |
| tilebase-noclaim/64,4,2 (sorted, no range claim) | 6.2 GB | 4.986 | 5.124 | ok (0.0039, 0 %) | rejected: x1.03 but the 0.303 ms sort is outside the timed call (bench code read); with it 5.289 ms, about 3 % slower than prod (teammate: "net gain 0") |
| tilebase / tilebase-noclaim, all configs | 0.3 GB | 5.224-5.714 | 3.710 | ok | slower (x0.65-0.71) |

Teammate's reading of the two failures (code read and experiment, second-hand): the chunked view multiplies load
instructions and register pressure by the number of views; in the claimed tile-base kernel the compiler folds the
scalar base into the 32-bit offset while the buffer descriptor still uses the argument base, so the offset
overflows; and even at the small pool that pointer form falls back to the slow path (about 5.2 ms).

### Value of a fix (estimates, not measured)

| option | estimate (teammate) | status |
|---|---|---|
| remove the slow path entirely | about 1.4 ms per layer, about 28 ms per PP stage per step, about 11 % of prefill compute | inference |
| per-2 GiB-segment launches: bucket each row's indices by segment (sort + count, about 0.3 ms), one launch per segment on a view with an honest range and `topk_length`, emit partial output + LSE, combine like split-K | 5.12 -> about 4.5 ms per layer, 4-5 % of prefill compute; needs an LSE output on the single-pass kernel | open, not implemented |
| non-Triton kernel (HIP / FlyDSL) using buffer-load `idxen` structured addressing: 32-bit row index x 576 B stride covers the whole pool | not estimated | open |
| shrink the device KV pool below 3.73 M tokens | would verify the cause directly, but the device prefix cache shrinks to about 35 % and host reloads (a stall source) rise; judged not worth it | not run |

The teammate ranked the per-segment fix below the HiCache eviction stall work (`hicache-evict-headroom`), because the
prefill GPU was only ~54 % busy and the scheduler stall was first-order.

Noise and replicates: each row is one benchmark invocation (10 timed iterations after 2 warm-ups). Repeated `prod`
measurements of the same shape agree within about 1 % (small pool 3.707 / 3.710 / 3.711 / 3.728 ms; 6.2 GB 5.119 /
5.124 ms; 90 GB random 5.203 / 5.205 / 5.210 ms).

## Environment

- One AMD MI355X GPU (gfx950), inside the serving image `${IMAGE}` (SGLang v0.5.22-based ROCm image + local
  patches, the same one the prefill used), Triton 3.7.0 as shipped in that image.
- Kernel under test: SGLang `sglang.kernels.ops.attention.dsa.triton_sparse_mla` (`triton_sparse_mla_fwd`,
  `_sparse_mla_fwd_split_dim_kernel`, `_sparse_mla_fused_kernel`, `_triton_sparse_mla_fwd_splitk`) of that overlay.
- Production context the shape was taken from: GLM-5.2 MXFP4 prefill at TP1 x PP4 (one rank per GPU, 64 heads per
  rank), prefill chunk 8192, FP8 KV with 576 B per token per layer, top-k 2048, per-rank device pool about 10.74 M
  tokens, one pool tensor per layer.
- Details in `items/env/environment.md`.

## Watch out

- The 2 GiB cliff is invisible in a microbenchmark that allocates only the requests' tokens. Always size the pool
  tensor as in production.
- The autotuner changes its pick across the cliff (`BLOCK_N` 64 -> 32); a config tuned on a small pool is not the
  production config.
- Some tile configs are silently wrong (`single/16,4,2`, `single/16,8,2`, `fused/16,128,8,3`, both claimed
  tile-base configs). Never read the ms column without the correctness column.
- The fastest-looking correct workaround (`tilebase-noclaim/64,4,2`, x1.03) excludes the 0.303 ms index sort it
  depends on; including it, 4.986 + 0.303 = 5.289 ms vs 5.124 ms prod, i.e. no gain (slightly slower).
- Microbench only. No end-to-end measurement exists for any of this; the 11 % and 4-5 % numbers are estimates.
- The cause is a code read of one Triton version (3.7.0) by a teammate; other Triton versions may place the limit
  differently. Mechanism of the slowdown inside the GPU (64-bit global loads vs buffer loads) is inferred from the
  compiler rule and the size step, not from a hardware counter.
- One source summary of this finding quotes "1.9 GB -> 3.71 ms" as the fast case and another "0.3 GB"; both are in
  the raw log (3.711 and 3.710 ms), so either is correct.
- A kernel-level win on the prefill does not translate one to one to throughput: the prefill GPU was only ~54 %
  busy in the matching trace (`prefill-step-anatomy`).

## Open directions

GLM-5.2 numbers here are priors from one microbenchmark campaign, not rules.

- Not tried / not isolated: the per-2 GiB-segment launches + LSE combine (est. ~4.5 ms per layer, open); a non-Triton
  kernel with `idxen` structured buffer addressing (open, not estimated); shrinking the device pool below 3.73 M tokens
  (the direct test of the cause; not run); any end-to-end measurement; a hardware counter confirming 64-bit global
  loads as the slow part; any Triton version other than 3.7.0.
- Could flip on another model / stack (inference): per-layer pool tensor below 2^31 bytes (smaller pool, smaller KV
  row, or a pool split per segment) -> no cliff; 8 or 16 heads per rank takes the gfx950 FP8-tuned path, a different
  kernel whose behaviour across 2 GiB was not measured; a different Triton version or a non-Triton DSA backend
  (`dsa-backend-choice`); a prefill GPU busier than ~54 % would make a kernel gain matter more e2e.
- If this lever stalls, step back: the teammate ranked it below the HiCache eviction stall (`hicache-evict-headroom`)
  because gaps, not kernels, were first-order (`prefill-step-anatomy`); structural options are the prefill
  parallelism / heads per rank (`prefill-pp4-tp1`, `shape-tp-width`), the pool-size vs prefix-hit trade-off
  (`prefill-kv-capacity`), and re-locating the binding stage (`bottleneck-localization`).
- Before a GPU run on a new model (cheap analysis): (a) compute pool bytes per layer vs 2^31; (b) read, with LSP /
  serena, `triton_sparse_mla_fwd` (the `H in (8, 16)` gate and the autotune / FP8 pruning list) and, in Triton,
  `triton/backends/amd/compiler.py` where `tt.pointer_range=32` is set; (c) in a prefill trace, read this kernel's
  per-layer time and its share of prefill GPU time, and the prefill GPU busy %. No GLM-5.2 upstream issue/PR is
  recorded for this node; searching Triton / SGLang issues for the 2 GiB buffer-load rule is a suggestion, not done.
  Decisive: per-layer time in the trace equals the small-pool microbench time, or pool < 2^31 -> experiment
  unnecessary; trace time equals the large-pool number and the kernel is a large share of a busy prefill -> run the
  microbench, then a fix.

## Mechanism (evidenced)

- Experiment: same indices and gathered bytes, only the pool tensor size changes; time steps from 3.711 ms at 1.9 GB
  to 5.120 ms at 2.3 GB and stays at 5.1-5.2 ms up to 90 GB, independent of placement and index distribution.
- Code read (teammate, second-hand): the Triton 3.7.0 AMD backend marks a pointer argument `tt.pointer_range=32`
  (enabling buffer loads) only when its storage or `ptr_range()` is <= 2^31 - 1 bytes.
- Link between the two (64-bit global loads are the slow part): consistent with both, not separately measured.

## Sources

- Teammate prefill-optimization notes (2026-10-27), section "sparse MLA microbench results" and the compute-flow
  document (shape, kernel path, per-layer time in the trace).
- Raw benchmark logs: sparse MLA config sweep (2026-10-27 18:15), pool-size runs (18:40), chunked / tile-base runs
  (18:50).
- Teammate scripts: the sparse MLA microbenchmark and the chunked / tile-base kernel variants (copied to
  `items/code/`).
