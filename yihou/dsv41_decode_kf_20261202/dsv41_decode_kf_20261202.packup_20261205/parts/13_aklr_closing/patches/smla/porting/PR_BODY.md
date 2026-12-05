perf(sglang): dsv4_sparse_decode@1.0, DeepSeek-V4.1-Flash's sparse decode attention at the DP-attention decode rows

Branch: `dorado269:dsv41-decode-smla` (head: `061ebd0e3`, see below), base `AMD-AGI/AKLR:main` `61fb0fce4`. Draft. Refs #509.

## Why

Under DP attention every rank of DeepSeek-V4.1-Flash runs all 64 query heads, so the SWA + ratio-4 top-k layers'
sparse decode (`hip_flash_mla.aiter_sparse_decode_fwd`) misses SGLang's 16-head swapab path and takes aiter's gluon
`pa_decode_sparse` with aiter's occupancy heuristic and SGLang's fp32 split combine, at 6 rows a request (DSpark block 5).
AKLR's `dsv4_decode_route` already sits on that function but declines 64 heads with a compressed list. This PR adds an
op for those calls whose kernel is a KernelForge result: the same gluon kernel with a launch plan raced per decode row
count (split count, heads per program, the combine folded into the attention launch, XCD placement, a row-crossing
tile walk, constant row widths).

## Scope

- **New contract `dsv4_sparse_decode@1.0`** (package `sparse_mla`, op type `sparse_mla`): the call as
  `aiter_sparse_decode_fwd` makes it on SGLang's V4 pool (padded 584-byte-slot pages): an SWA list and a compressed
  list per token (-1: none), the per-head sink, `sm_scale`, and the optional inverse RoPE (`freqs`, `positions`,
  SGLang's `inv_rope`). A reference (`reference.py`) and a baseline (SGLang 0.5.23's `aiter_sparse_decode_fwd` itself).
- **Two Triton (gluon) schemas**, the same kernel sources, without and with the inverse RoPE: 64 heads, SWA page 256 x
  128 slots, compressed page 128 x 512 slots (both as a GPU probe of D found them, see "Since `59449fc40`"), at 21 decode row counts: 6 x graph batch {1-8, 10-32 step 2, 40}, i.e.
  6-240 rows, the CUDA-graph-padded verify rows of 1-40 running requests a rank. Rows 6-120 take the raced split plan
  with the folded combine, 132-168 the row-crossing walk, 180-240 one split of 64-head programs.
- **`dsv4_decode_route` (extended, still `versions=("0.5.23",)`, one route per target)**: any call with a
  compressed list, bf16 q and contiguous index lists is first offered to the op (both pools as SGLang hands them
  over, the fp8 view of its uint8 pages, passed on as uint8); whatever the op does not serve
  (no schema at that Point: other head counts, the ratio-128 layers, other row counts) continues on the route's
  existing path unchanged. `AKLR_DSV4_SPARSE_DECODE=0` turns the op off with the rest of the route; `=bitwise` keeps the op off (its results are not SGLang's bits) and the route's bitwise case on.
- Not covered: the ratio-128 layers (their compressed list's width follows the context), the SWA-only layers, 16 / 32
  heads (TP), the DSpark draft's rows (5 a request), rows above 240. No aiter or SGLang change.

## Tradeoffs

- The kernel ships as AKLR sources, not as an aiter PR: `sparse_mla.py` is aiter's gfx950 gluon `sparse_mla.py`
  as KernelForge left it (FOLD, ROW_CROSS, UNI_*_W, the split-ordering and XCD changes), whole, with its three aiter
  helper imports inlined (`remap_xcd`, `strip_annotate`) or dropped (`make_kernel_repr`, kernel names only).
  `kernel.py` restates aiter's `_pa_decode_sparse_gfx950_gluon` for this one format (fp8 DSv4 pages, both lists),
  with the plan. The same kernel could later go to ROCm/aiter as `pa_decode_sparse`'s gfx950 options; not needed
  for this op.
- The fold's and the row-crossing walk's arrival counters are allocated and zeroed in `run` on every call
  (`torch.zeros`, ops tutorial rules 4 and 7), and the uniform row pointers are built per call too: no tensor is kept
  between calls. The cost is one extra zero-fill of the counter buffer (rows x head blocks x 32 int32) per call at the rows that fold
  (6-168); its time is in the kernel's bench numbers only once validation runs on a GPU (not run). KernelForge's
  version kept one zeroed counter buffer per shape instead; its per-op speedups quoted below were measured with that
  version, not with this one.
- The inverse RoPE runs as a second (Triton) launch on the bf16 output, as SGLang's own one-split path does, not in
  the attention launch's epilogue: aiter's epilogue excludes the fold and the row-crossing walk.
- `sm_scale` is a compile-time constant of the gluon kernel (as in aiter): a new scale compiles a new variant on its
  first call. SGLang passes one scale per model.

## Verification

**Environment**: `703629d65` (re-runs in the "Since" sections), base `61fb0fce4`; CPU only (no GPU run yet), Python 3.13, torch 2.12.1+cpu,
FlyDSL 0.5.5 (pip), pydantic 2.14, ruff 0.15.12.
**Gate overrides**: none.

### Contracts

```text
$ python -m aklr export check
rc=0
```

Workloads: NOT from an `AKLR_EXPORT` run (not run, see Not run). The row counts are the decode verify rows of
DeepSeek-V4.1-Flash with DSpark block 5 (6 rows a request) at SGLang's decode graph batch sizes for 1-40 running
requests a rank; the head count (64), the SWA width 128, the compressed width 512, the page sizes (256 SWA, 128
compressed) and the bench pool sizes (1165 SWA / 349693 compressed pages) are those a GPU probe of the decode engine's
calls showed on every rank (see "Since `59449fc40`"). The row counts are not from that probe (it saw rows up to 1008 and
1536, the latter refused by the route's `>= 1024` guard); whether D calls exactly these 21 row counts is UNVERIFIED
until the export below runs.

### Declarations

| contract | reference states | baseline calls | upstream @ commit |
|---|---|---|---|
| `dsv4_sparse_decode@1.0` (new) | float32: each slot decoded as `code * 2**(exp - 127)` for the 448 fp8 codes (exponent byte per 64 codes in the page trailer) then the 64 bf16 RoPE values; per head `softmax([q . k * sm_scale over both lists' valid slots, sink])` without the sink's column, times the keys (value = key, 512 wide); with `freqs`: the last 64 values as 32 complex pairs times `conj(freqs[pos, 2i] + i freqs[pos, 2i+1])`; output rounded to bf16 once | `sglang.srt.layers.attention.hip_flash_mla.aiter_sparse_decode_fwd(q[n,1,h,512], k_cache, indices[n,1,w], attn_sink, sm_scale, extra_k_cache=..., extra_indices_in_kvcache=..., inv_rope=(freqs, positions) or None)`: aiter gluon `pa_decode_sparse(skip_reduce=True)` + `gfx_sparse_split_reduce`, or one split + `_apply_inverse_rope` | SGLang 0.5.23 @ `297e54fd` (`python/sglang/srt/layers/attention/hip_flash_mla.py:56-151`) |

The reference was checked on CPU against an independent restatement (Forge's `op_smla` reference: page dequant,
softmax with the sink column, `view_as_complex` inverse RoPE) at both small Points: max |difference| 0.0.

### Kernels

Not measured by `aklr validate` yet (no GPU run on this head). What exists is KernelForge's own measurement of the
same kernel and plan (commit `7c59eef` of the campaign; round 3, `5385992`, in "Since `185aab284`"), which differs
from what CI will measure:

| contract | schema | measured | accuracy (bound) | speedup (Forge harness, not AKLR) |
|---|---|---|---|---|
| `dsv4_sparse_decode@1.0` | `dsv4_sparse_decode_padded_pages_..._extra_page_size128_.../7052455b` (no inverse RoPE) | 0/21 | - (SqnrBound 25 dB) | Forge: rows 6-120 1.448x, rows 132-240 1.534x (min 1.478x), against SGLang 1.0.0.dev20261201's own call |
| `dsv4_sparse_decode@1.0` | `dsv4_sparse_decode_inv_rope_pos_padded_pages_..._extra_page_size128_.../9312457f` | 0/21 | - (SqnrBound 25 dB) | not measured anywhere |

Forge's setting vs this PR's bench (each may move the ratio; none measured): Forge timed SGLang 1.0 nightly
(`5d521f0d2a`, aiter `581579ab`) as the baseline, not 0.5.23 + the image's AITER; both its pools had 256-slot pages and
were small (under 2 GiB, so the kernel takes buffer loads and the row-crossing walk), while this PR's bench sizes put the
compressed pool at 26.2 GB (the probe's 349693 pages of 74880 bytes), where the kernel takes 64-bit global loads and rows 132-168 fall back from the row-crossing
walk to the grid launch; Forge passed no inverse RoPE.

`python -m aklr validate --validators audit --base upstream/main <the 2 schemas>`: **passed, 0 findings** (static,
CPU).

### End to end

Not run (see Not run). This PR extends a route, so it needs >= 2% with `AKLR_DISABLE=dsv4_sparse_decode@1.0` vs on.
Indirect evidence only, on another SGLang: on SGLang 1.0.0.dev20261201 PD (2P1D, D = TP4 DP attention 4 EP4,
DSpark 5, AgentX c320), six KernelForge ops including this kernel and plan, installed by a site overlay (not AKLR),
gave +2.5% tok/s/GPU and +14.4% interactivity p50 over the image, single run; this op alone was not isolated. An
offline step A/B there (this kernel + two others, L128k) gave -4.6% to -4.9% decode step time at 8 / 32 / 40 requests
a rank.

### Code

`pytest tests` (CPU, FlyDSL 0.5.5): **1699 passed, 366 skipped** on the head; `tests/core tests/plugins/sglang` on the head
947 passed / 345 skipped vs 939 / 343 on base `61fb0fce4` (the difference: the two new small Points in
`tests/plugins/sglang/cases.py`). No new unit test (the route change is a guard and a call; tests/AGENTS.md). `ruff check`,
`ruff format --check` on the changed files: clean. `scripts/lint/check_{lint_scripts,no_comments,tests_layout,tests_scope}.py`:
OK. No `aklr/core` change; no schema or measurement version change. CI's `aiter-test` / `sglang-test` / `vllm-test`:
not run (needs `ci:gpu`).

### Since `f068c49bd`

Review found the kernel kept tensors between calls (`@functools.cache` of the zeroed arrival-counter buffer and of the
uniform row pointers), against ops tutorial rules 4 and 7. Both are now built in `run` on every call
(`torch.zeros` / `torch.arange`); the gluon kernel, the plan and the launch arguments are otherwise unchanged. The
two schema files are regenerated with the new `kernel.py` (hence the new names `5072cd13` / `cc0f3d00`); their
workloads are unchanged. Re-run on this working tree, CPU only: `python -m aklr export check` rc 0;
`python -m aklr validate --validators audit` on the two schemas: passed, 0 findings; `pytest tests`: 1699 passed,
366 skipped; `pre-commit run --files` (the two schemas): passed; `ruff check` on `kernel.py`: clean. The extra memset
is not measured (no GPU).

### Since `703629d65`

On MI355X (`lmsysorg/sglang:v0.5.23-rocm10-mi35x`, sglang `297e54fd`), `aklr validate --validators audit,bench`
ended every `dsv4_sparse_decode` workload in a platform fault: `Dsv4SparseDecodeBaseline.baseline() got an unexpected
keyword argument 'kv_cache_layout'`. The bench calls the Baseline with the whole call (`ContractWorkload._call`: the
API's parameters plus the layout variant's detect fact `kv_cache_layout`), and `baseline.py` did not take it. It now
takes `kv_cache_layout="row_major"` (as `FlashMlaWithKvcacheBaseline` does) and calls sglang's
`aiter_sparse_decode_fwd` unchanged; its positional `q, k_cache, indices, attn_sink, softmax_scale` and keywords
`extra_k_cache`, `extra_indices_in_kvcache`, `inv_rope` match sglang `297e54fd`'s `hip_flash_mla.py`. The Reference
(`**_`) and the kernel's `run` (explicit `kv_cache_layout`) already took it; all three now bind the contract's full
call. Re-run on this working tree, CPU only: `python -m aklr export check` rc 0; `python -m aklr validate --validators
audit --base upstream/main` on the two schemas: passed, 0 findings; `pytest tests`: 1699 passed, 366 skipped;
`pre-commit run --files baseline.py`: passed. The bench is not re-run (no GPU).

### Since `185aab284`

Two commits.

**`f0b8c6136`, KernelForge round-3 kernel.** Both schemas' sources move from the round-2 result (`7c59eef`) to round 3
(`5385992`, 7 iterations on top), ported as round 2 was: `sparse_mla.py` is round 3's aiter gluon `sparse_mla.py` with
the same three import edits (checked: the port's diff against Forge's file is line-for-line the round-2 port's diff);
`kernel.py` takes round 3's driver and plan changes: row 24 now 5 splits of 16-head programs (was 10 of 64); rows 180,
192, 240 set `MX_QK` (Q.K over the 384 leading fp8 NoPE dims on scaled e4m3 MFMAs, from the cache's raw bytes and
ue8m0 scales, Q quantized per head once a program); 64-head programs gather the next tile before staging the current
one (`DSV4_PREFETCH=3`), after it with `MX_QK` (1); the row-crossing walk at 3. Workloads unchanged; new schema names
`c948cc26` / `11913c73` (sources only differ). KernelForge's own numbers for `5385992` (its harness, SGLang 1.0
nightly baseline, not AKLR): S 1.523x (min case 1.327x), M 1.656x (min case 1.599x), noise 1.15, vs S 1.450x / M 1.539x
at the round-3 start (= round 2). Not measured by `aklr validate` (no GPU).

**`59449fc40`, the route reaches the op.** A c320 PD run on `lmsysorg/sglang:v0.5.23-rocm10-mi35x` (2P1D, D TP4 DP
attention 4, AKLR_TRACE=all on D) showed the route called on every rank but no `dsv4_sparse_decode@1.0` dispatch at
all: `_sparse_decode_op` returned `out_of_contract` on a guard before calling the op, silently. From SGLang
`297e54fd`'s source: a DeepSeek-V4 server resolves `kv_cache_dtype` `auto` to `fp8_e4m3`
(`arg_groups/overrides.py:892-913`), and the V4 pool's `get_key_buffer` returns its uint8 pages viewed as that dtype
when the store dtype differs (`mem_cache/deepseek_v4_memory_pool.py:367-371`); `aiter_sparse_decode_fwd` views them back
with `.view(torch.uint8)` (`hip_flash_mla.py:112,122`). The route required `k_cache.dtype == uint8` and
`extra_k_cache.dtype == uint8`, which such a call cannot meet. The route now takes any 1-byte pool and passes the op
`.view(torch.uint8)` (same bytes and strides). Checked on CPU: an fp8-viewed padded pool built as SGLang builds it
(`[:, :page_size * 584].view(pages, page_size, 1, 584)` of `[pages, ceil(page_size * 584 / 576) * 576]`) passes the
guard, its uint8 view meets `Deepseekv4KvPages`' storage test, and the contract's fast key maps the call at 12 rows to
`dsv4_sparse_decode_padded_pages_n_heads64_page_size256_n_indices128_extra_page_size64_n_extra_indices512` (and the
`inv_rope_pos` scenario with freqs and int64 positions); the same call with the fp8 view keys to nothing. Whether the
other guards hold on D (q contiguous, int32 contiguous index lists) and whether D's Points are these (page sizes 256 /
64, widths 128 / 512, positions int64) is UNVERIFIED: the next run shows it. For that, a call the route cannot offer
the op is now traced: under `AKLR_TRACE` (op layer) as `[aklr op] contract=dsv4_sparse_decode@1.0 scenario=- point=-
result=fallback kernel=- reason=out_of_contract`, and once per process and guard as `[aklr route] dsv4_decode_route:
dsv4_sparse_decode@1.0 not called: <guard> (<each tensor's shape, dtype, strides>)`. A call that passes now reaches
the op's dispatch, which traces its Point (served, or `no_workload` for rows outside the schemas: draft rows, rows above
240, the ratio-128 layers).

Re-run on this head, CPU only (Python 3.13, torch 2.12.1+cpu, FlyDSL 0.5.5): `python -m aklr export check` rc 0;
`python -m aklr validate --validators audit --base upstream/main` on the two schemas: passed, 0 findings; `pytest
tests`: 1699 passed, 366 skipped (head `185aab284` the same: 1699 / 366; current main `13fecdce7`: 1798 / 389, its own
newer tests); the branch merges into `13fecdce7` without conflicts; `pre-commit run --files` (changed files): passed;
`ruff check` on `kernel.py`: clean.

Still unverified on a GPU: that the 0.5.23 image's Triton compiles round 3's kernel (its `Cfg` now builds
`gl.amd.cdna4.get_mfma_scale_layout` / `compute_efficient_padded_shared_layout` layouts for every launch, not only
`MX_QK` ones; KernelForge compiled it on SGLang 1.0 nightly's image); accuracy and speedup of every workload; the
served Points on D; the end-to-end delta.

### Since `59449fc40`

A GPU probe of the decode engine (`lmsysorg/sglang:v0.5.23-rocm10-mi35x`, D = TP4 DP attention 4, DSv4 V4 layout)
recorded the tensors `aiter_sparse_decode_fwd` receives, the same on every rank:

| tensor | shape | dtype | stride |
|---|---|---|---|
| `k_cache` | (1165, 256, 1, 584) | float8_e4m3fn | (149760, 584, 584, 1) |
| `extra_k_cache` | (349693, 128, 1, 584) | float8_e4m3fn | (74880, 584, 584, 1) |
| `q` | (n, 1, 64, 512) | bfloat16 | contiguous |
| `indices` / `extra_indices_in_kvcache` | (n, 1, 128) / (n, 1, 512) | int32 | contiguous |

`inv_rope` present; n up to 1008, and 1536 (above the route's `n >= 1024` guard). The compressed pool's pages hold
**128** slots, not 64 as both schemas assumed (`extra_page_size` is a constant axis of the schema Point, read from the
pool's `shape[1]`, so no call of D could match them). Both pools are page-padded (149760 = 260 x 576, 74880 = 130 x 576,
not 256 x 584 / 128 x 584), the layout the `padded_pages` variant (`Deepseekv4KvPages`) already declares.

Change: the two schemas regenerated with `extra_page_size` 128 and the probe's pool sizes as bench sizes (`n_pages` 1165,
`n_extra_pages` 349693; were 10543 / 105428); page size 256, widths 128 / 512, 64 heads, the 21 row counts, the kernel
sources and the contract are unchanged. New names `..._extra_page_size128_n_extra_indices512` (`7052455b` /
`9312457f`). No code change: read, not run, the kernel takes both pools' page strides from the tensors
(`kernel.py` `run` passes `cache.stride(0)` / `extra_cache.stride(0)` as `main_cs0` / `extra_cs0`; `sparse_mla.py`'s
`fp8_dsv4_mla` gather addresses a slot at `page * cs0 + slot * 576` and its exponents at
`page * cs0 + 576 * page_size + slot * 8`; the page size is the pools' `shape[1]`); the Reference reads pages through
`reshape`, a view that keeps the padded stride; the bench encodes both pools with `Deepseekv4KvPages`, i.e. padded as
SGLang pads them.

Re-run on this head, CPU only (Python 3.13, torch 2.12.1+cpu, FlyDSL 0.5.5): `python -m aklr export check` rc 0;
`python -m aklr validate --validators audit --base upstream/main` on the two schemas: passed, 0 findings; `pytest tests`:
1699 passed, 366 skipped; `pre-commit run --files` (the two schemas): passed. Two ad-hoc CPU checks (scripts outside the repository, not
committed): (1) fp8-viewed pools built with the probe's exact shapes and strides (`[pages, ceil(ps * 584 / 576) * 576]`
sliced and viewed, 1165 x 256 and 349693 x 128), q / index lists as in the probe, through the route's op guard
(`_sparse_decode_op`, with the op call captured) and the contract's fast key: rows 6, 12, 120, 168, 240 key to the
`inv_rope_pos` schema with `inv_rope` and to the other one without; rows 1008 key to no committed Point (the op's
`no_workload`); (2) the Reference on `Deepseekv4KvPages`-padded pools (pages 256 / 128, strides as the probe) equals it
on the dense pools with the same bytes, max |difference| 0.0.

Still unverified without a GPU: everything in "Since `185aab284`"'s last paragraph; that the kernel at the 26.2 GB
compressed pool is accurate and faster (64-bit loads, no row-crossing walk at 132-168); that D's row counts are the 21
here.

## Not run

All GPU checks. The exact commands:

1. Kernel validation on MI355X in CI's SGLang image with the stack's AITER (fills the Kernels table):

   ```bash
   docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host --shm-size 64g \
     -v "$PWD":/aklr -w /aklr \
     lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5 bash -lc '
     AITER_USE_SYSTEM_TRITON=1 pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@a6c759b1fc700cbe856ebc57770c549ac010ea3b" &&
     pip install -e . &&
     python -m aklr validate --base origin/main --validators audit,bench --num-trials 3 \
       aklr/plugins/sglang/layers/sparse_mla/impls/triton/dsv4_sparse_decode_*/*.json'
   ```

2. CI's `sglang-test` locally, same image (route parameters against the installed SGLang, every sglang schema):

   ```bash
   pytest tests/plugins/sglang && python -m aklr validate --under aklr/plugins/sglang
   ```

3. Workload provenance: `AKLR_EXPORT=1 AKLR_EXPORT_DIR=/abs/outside/aklr_export` on the e2e server below for one sweep,
   then `python -m aklr export --from /abs/outside/aklr_export --to /abs/outside/aklr_export_out`, and compare its
   `dsv4_sparse_decode` Points with the 21 here (row counts, page sizes, widths; whether the model passes `inv_rope`).
4. End to end, >= 2%: the recipe `benchmarks/perf/e2e_perf/recipes/DeepSeek/mi355x/sglang/serving.dsv41flash-fp4-tp4.json`
   with DP attention so that a rank runs 64 heads (`--tp 4 --dp-size 4 --enable-dp-attention`; that this launch works on
   0.5.23 with DSpark is UNVERIFIED), `SGLANG_PLUGINS=aklr`, concurrency 8 / 32 / 64 / 128 / 160 (1-40 requests a rank),
   the e2e client's arguments; one server per arm:

   ```bash
   # ops on (this PR's measurements from step 1): AKLR_MEASURED_DIR=<validate's measured schemas> (or AKLR_MIN_SPEEDUP=0)
   # ops off: the same plus AKLR_DISABLE=dsv4_sparse_decode@1.0
   AKLR_TRACE=all ...   # once, to confirm result=served for dsv4_sparse_decode@1.0 at the listed rows
   ```

5. Accuracy: GSM8K 5-shot (InferenceX `infx/evals/gsm8k.yaml`) on the step-4 DP-attention server with the op on
   (no `SGLANG_SIMULATE_ACC_*`), this PR vs main.

Also not done: a CPU/GPU check that the 0.5.23 image's Triton (3.8.0 per #469) compiles the gluon kernel (it was
developed on SGLang 1.0 nightly's image; Triton version there UNVERIFIED); the ratio-128 layers and the draft rows.

## Risk

Affects: DeepSeek-V4 sparse decode on SGLang 0.5.23 with AKLR on, gfx950, only where a rank runs 64 heads (DP
attention) and the call matches a schema Point (the SWA + ratio-4 layers at 6-240 rows); every other call takes the
route's existing path.

If wrong: wrong attention output (the bound and the reference catch it in validation); a wrong or missing merge inside one launch (the counters are zeroed before every launch; per the kernel's comments the distributed merge waits with a bound and the last-arriver merge counts arrivals; not exercised on a GPU in this PR); or a slower step at the bench's large-pool regime, which validation would demote.

Undo: `AKLR_DISABLE=dsv4_sparse_decode@1.0` (or `AKLR_DSV4_SPARSE_DECODE=0` for the whole route); otherwise `git revert`.
No schema or measurement version changes.
