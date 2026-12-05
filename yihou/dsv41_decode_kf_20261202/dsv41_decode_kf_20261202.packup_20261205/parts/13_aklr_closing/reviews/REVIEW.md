# Adversarial review of the 5 AKLR draft branches (read-only), 2026-12-04

Reviewed: dorado269/AKLR `dsv41-decode-{mhc,smla,indexer,moe,gemm}`, all based on upstream/main `61fb0fce4`.
Against: CONTRIBUTING.md, .github/pull_request_template.md, docs/acceptance_criteria.md, docs/ops_tutorial.md
(kernel rules 1-9), aklr/plugins/README.md (rules for routes), aklr/plugins/aiter/README.md (kernel ABI, `requires`),
tests/plugins/sglang/test_hook.py, SGLang 0.5.23 @ `297e54f`, and the Forge final trees.

Method notes:
- Forge final trees were rebuilt in `review_scratch/` by `git am` of `final_r2_20261203/patches/<engine>/*` onto
  copies of `forge/kit_r3/stage/engine_<engine>` (gemm 950c607 and moe 97b6aa9 from `forge/ab_overlay5/src`). All
  patches applied cleanly, but the rebuilt base tree hashes did not equal the README's, so "identical to Forge" below
  means identical to that rebuild.
- Kernel identity = AST comparison of every `@triton.jit` / `@gluon.jit` function (`review_scratch/cmpjit.py`) plus
  plain `diff` where useful. Host-side launch code (`run`, plan tables) was not compared line by line.
- Route signatures = AST comparison against 0.5.23 (`review_scratch/sig.py`): all 5 MATCH (names, order, defaults,
  `**_`).
- No GPU was used. Nothing outside `/var/tmp/yihou/aklr_pr/review_scratch/` and this file was written.

## Cross-cutting (all 5)

| check | result |
|---|---|
| commit author / Signed-off-by / Co-Authored-By | yihou <yihou@amd.com> / present / absent, all 5 |
| pushed refs | `git ls-remote dorado269/AKLR` heads equal the local HEADs (bdd65669, 768493c0, 753e5461, 82bbe040, f068c49b) |
| route signature vs 0.5.23 target | MATCH x5 |
| one route per target | no new duplicate: mhc/smla/moe extend the existing route; gemm and indexer targets have no route on main |
| `versions` | all `("0.5.23",)`; none serve the 1.0 nightly (expected) |
| e2e config | gemm, smla, mhc and moe are only reached with DP attention (64 heads / unfused shared expert / `_can_fuse_mhc` false / EP4). CI's `dsv41flash-fp4-tp4` recipe is TP4, no DPA, `--enforce-shared-experts-fusion`: the 2% A/B has to run on a DPA decode config on the 0.5.23 image, which nobody has booted yet |
| `tests/plugins/sglang/cases.py` | mhc hunk at line 1357 and gemm hunk at 1365 are 8 lines apart: expect a rebase conflict when landing one by one (indexer 1316, smla 181) |
| user's 1.5x KF hand-off bar (memory, 11-27) | Forge per-op: mhc 1.78/1.76x; indexer 1.27-1.75x; smla 1.45/1.53x; gemm 1.058-1.70x (most rows < 1.5x); moe 1.156/1.140x. AKLR's own bar is 1.05x per kernel file + 2% e2e per route |

## mhc (`deepseek_v4_hc_boundary_norm_mxfp8@1.0`, 753e5461)

Blocking: none found by reading.

- Kernel: 29 jit functions; 28 AST-identical to Forge 9c51a1a, `_k2_sinkhorn_row` differs only by
  `_hb._hc_rcp` -> `_hc_rcp` (same function, module prefix dropped).
- Kernel ABI: only `functools.cache` of `_num_cus` (an int); no cached tensors, no sglang/aiter import.
- Deferral correctness (read on 0.5.23): every consumer of a held boundary materializes before reading `y` /
  `residual_out` or calls the norm: `deepseek_v4_hip.input_norm` (3 branches), `input_norm_fake_quant`,
  `post_attention_norm`, `HcCoefficients.pre/post/comb/tensors()`, `_make_mhc_fusion`. `flush` replays
  `hc_boundary_fused_deferred` exactly (compared to `mhc_boundary_hip.py:713-786`) and goes through #469's
  `_hc_boundary_partials` route, so the "ops off" arm = #469.
- Eps: workloads use 1e-20; AKLR's own `monokernels/deepseek_v41/__init__.py` has `rms_norm_eps=1e-20`. #469's
  `deepseek_v4_hc_sinkhorn` schema stores rms_eps 1e-6. Scalars are not in the dispatch key (only interval checks in
  fastkey; recorded by `_recorder`), so this does not decide dispatch.
- Review risk (convention, not a rule violation I can cite as blocking): the boundary route returns sglang's
  output buffers unwritten with the launch deferred to another target's route; plugins/README says a route "must
  return exactly what it returns". Expect a reviewer question; the PR body explains it.
- On the CI TP4 recipe `_can_fuse_mhc` is true and the boundaries are called with `x=None` -> the route falls back:
  the op is reached only under DP attention.

## smla (`dsv4_sparse_decode@1.0`, f068c49b)

Blocking:
1. Kernel state across calls. `kernel.py` holds `@functools.cache def _counters(size, device): torch.zeros(...)`
   and passes it as `cnt_ptr` to every launch of that shape, relying on each launch leaving it zero. ops_tutorial
   rules 4 ("Keep no state ... nothing computed from the arguments is kept for the next call") and 7 ("Scratch memory
   is allocated inside `run`"). `_uniform_indptr` also caches a device tensor. The gemm port dropped its split-K rows
   for the same rule, so the set is inconsistent as submitted. Additional hazard: a counter left non-zero (aborted
   launch, two graphs of one shape replayed concurrently) poisons every later call. Fix: per-call `torch.zeros`
   (one memset) or a self-contained fold, then re-measure.

Other:
- Kernel: `sparse_mla.py` vs Forge 7c59eef: 56 diff lines, all the 3 aiter imports replaced by inlined
  `strip_annotate` / `remap_xcd` and 2 `repr=make_kernel_repr(...)` decorator args removed. The inlined helpers were
  not compared to aiter's source (not located in time).
- Baseline path is right for the default layout: 0.5.23 `SGLANG_DSV4_KV_LAYOUT` defaults to "v4" (584-byte slot),
  where `aiter_sparse_decode_fwd` takes `pa_decode_sparse`, not `compact_attention_hip`.
- The op is offered after the route's existing gate (`n < 1024`, `hip_attn_kv_splits()==0`); `topk_length` is
  ignored as sglang's own V4 path does ("callers fold topk_length into the index lists").
- PR body: first line is `Title: ...`; no GSM8K line in Not run (gemm and smla only).

## indexer (`dsv4_indexer_source_verify@1.0`, 768493c0)

Blocking:
1. Kernel imports SGLang: `kernel.py` does `from sglang.kernels.ops.attention.dsv4.topk import plan_topk_v2,
   topk_transform_paged_v2`. `_kernel.py`: `Library = Literal["aiter", "mori"]`, "a new one is a code PR first, with
   its distribution in aklr/core/platform/toolchain.py"; aiter/README: `requires` names "every library it imports
   beyond torch". `export check` passes only because `requires_error` checks imports ∩ LIBRARIES. No kernel on main
   imports sglang. Needs a core PR adding `sglang` to `Library`, or vendoring the top-k.
2. 2% e2e is out of reach as scoped: the PR's own profile puts all indexer logits + top-k at 2.0% of step kernel
   time over every indexer layer; this op covers the candidate-source layer only.

Other:
- PR body honesty: it quotes Forge's 1.27-1.75x as "same 607d64c code", but the AKLR chain is a recomposition:
  `rowgroup.py` is Forge's file with only 3 imports changed (verified), while `_gather_candidate_blocks_kernel` and
  `_map_compact_selection_kernel` differ from Forge's `candidate_blocks_hip.py` (WHOLE_BLOCKS / RAW_ONLY / SORT
  branches removed; the page table is read at the sequence's first row instead of each row), `_row_lens_kernel` is
  new, and both top-k passes are SGLang's v2 composed in `run`. The Forge number is not a measurement of this chain.
- `table_columns16388` = `rowgroup_table_columns(1048576, ratio 1, 64)`: only the default context length matches;
  any `--context-length` gives another width and no workload.
- `run` allocates a float32 logits plane of n_rows x 1,048,832 (1.0 GB at 240 rows) per call. Whether SGLang's own
  path holds the same plane was not checked.
- The contract's per-sequence page-table / consecutive-length assumption is unverified on a server (PR says so).

## moe (`fused_moe@1.0` EP4 route extension, 82bbe040)

Blocking:
1. No kernel: the new schema has no `kernel.sources` (extracted: `requires=None`, sources `[]`). Every EP4 call the
   extended route takes falls back inside the route, so this revision serves nothing and cannot show the 2% e2e that
   "makes an existing route handle more cases" requires. The Forge 97b6aa9 port (7133-line `fused_moe.py` + 3 FlyDSL
   modules into a self-contained FlyDSL schema on FlyDSL 0.4.0) is outstanding.

Other:
- `expert_mask` on 0.5.23: `StandardDispatcher.expert_mask_gpu` is `.to(torch.int32)` (standard.py:257-263), matching
  the route's dtype check; `AiterRunnerCore.run` passes `expert_mask=quant_info.expert_mask` (aiter.py:330).
- Workloads (4 x 6 x bucket) are from the 1.0 deployment; Forge capture saw 504-528 rows at bucket 22 (= 4 x 6 x 22),
  consistent; on 0.5.23 read from code only.

## gemm (`mxfp8_linear@1.0`, bdd65669)

Blocking: none found by reading.

- Kernel: `_paired_a_scales`, `_uniform_b_scales` AST-identical to Forge 950c607; `_ring_scales`, `_ring_kernel`,
  `_ragged_ring_kernel` are Forge's with split-K removed (`ws_ptr`, `cnt_ptr`, `SPLITS`, `SOFF`/`KOFF`, the
  split fold branch; `pid` -> tile mapping equals Forge's `SPLITS == 1` branch). Disclosed in the PR body. The
  "same AMDGCN at all 35 configs" claim is the porter's; not reproduced here.
- Kernel ABI: `_launch_for` caches configs only; no tensors cached, no aiter import.
- Reached only with `--fp8-gemm-backend aiter`: 0.5.23 `resolve_block_fp8_mxfp8_backend` gives `GFX95_MXFP8_NATIVE`
  for auto on gfx950. CI recipe sets aiter; our D config must too.
- Baseline aiter is the image's `285579b6`, not Forge's `581579ab`; rows at 1.058-1.066x in Forge are at risk of
  `aklr validate` dropping them (PR says so).
- Not checked: whether under DPA + EP the unfused shared expert's gate_up/down see local rows (6 x bs) or the DP-gathered
  rows (4 x 6 x bs); the `AKLR_EXPORT` run settles it.
- Porter wrote two files in `/tmp` outside the work dir (disclosed, left in place).
- PR body: starts with a `# feat(...)` heading; no GSM8K line.

## Blocking summary

| op | blocking defects |
|---|---|
| mhc | none found by reading (GPU validate + DPA e2e A/B still required) |
| smla | cached counter buffer kept across calls (ops_tutorial rules 4 and 7) |
| indexer | kernel imports sglang (not an allowed `requires` library); 2% e2e unreachable for one layer; PR body attributes Forge's speedup to a chain it does not ship |
| moe | no kernel in the schema: route extension serves nothing |
| gemm | none found by reading (GPU validate + DPA e2e A/B still required) |

## Re-review (2026-12-04, read-only, smla / moe / indexer after fixes)

Checked by reading the branch heads, the schema JSON sources, the fixers' scratch sources and logs. No GPU, nothing
run except reads of JSON/sources. Cross-cutting rows above unchanged (DPA decode config on 0.5.23 still unbooted;
1.5x hand-off bar still missed by smla rows 6-120, moe, parts of indexer).

| op | local head | remote head | blocking defects from first review | ready for draft |
|---|---|---|---|---|
| smla | `f068c49bd` + staged, uncommitted | `f068c49bd` (old, defect present) | 1 fixed in working tree | no, until committed + pushed |
| moe | `091875f20` (local only) | `82bbe0408` (kernel-less) | 1 fixed locally | no, until pushed |
| indexer | `d37381b04` | `d37381b04` | 1 fixed, 3 fixed, 2 mitigated and disclosed | yes |

### smla
- Fixed (staged schemas `5072cd13bf6b9ed8.json`, `cc0f3d001be461a8.json`): `run` passes
  `cnt_ptr=torch.zeros(counters, ...)` per call; `_uniform_indptr` no longer cached. Remaining `functools.cache`:
  `_device` (ints), `_triton_ge_38` (bool), `_launch_config` (shape tuple, no tensors) - consistent with rules 4/7.
- PR body: plain title line now; GSM8K in Not run. Head reference reads "the commit after f068c49bd": must get the
  real sha (lines 3 and 53) after commit.
- Not ready: the fix is not committed or pushed; the remote branch still carries the cached counter. Forge's
  1.45/1.53x was measured with the self-reset counter, so the per-call memset cost is unmeasured.

### moe
- Fixed locally: `c670e72552835ecb.json` has 18 FlyDSL sources (fixer said 19; JSON holds 18), `requires`
  `{"flydsl": ">=0.4.0"}`, 21 workloads, no `aiter`/`sglang` import in any source. Cached functions (`_plan`,
  `compile_*`, `_p23_block_size`, `_compute_sub_tokens`, `get_cu_num`, `wave_size_of`) return compiled kernels /
  ints / tuples; all device buffers are `torch.empty` inside `run`. Commit signed off, author yihou.
- Not ready: `091875f20` is not pushed; a draft opened now would show the kernel-less `82bbe0408`. Kernel has
  only compiled (FlyDSL 0.4.0/0.4.2), never run; weight layout under 0.5.23 EP4 and the 21 row counts are read
  from code, not measured. Forge's per-op 1.156/1.140x is below the 1.5x hand-off bar.

### indexer
- Blocking 1 fixed: all three schemas' sources contain no `sglang`; top-k is `aiter.ops.topk.top_k_per_row_decode`
  (signature matches aiter 285579b6 source in `work/aiter_topk_285579.py`: `logits, next_n, seqLens, indices,
  numRows, stride0, stride1, k=...`); `requires` names `aiter`. `aiter >=0.1.21` floor not verified.
- Blocking 3 fixed: PR body has "What is Forge's and what is not" and states the speedup comes only from
  `aklr validate`.
- Blocking 2 mitigated: scope now all 8 layers (source/plain/reindex contracts, 21 workloads each); body states
  plainly that 2% e2e is unlikely (indexer logits + top-k = 2.0% of kernel time in the one profile). Acceptable for a
  draft as disclosed; it remains the likely reason the PR cannot leave draft.
- Cached state: `_plan_for` / `make_fp4_mqa_plan` return frozen `Fp4MqaPlan` (scalars/bools) and an int; all
  buffers `torch.empty` per call. OK by rules 4/7.
- pytest: 34 failures identical to main (`fail_main.txt` == `fail_branch.txt`).
- New risks: aiter top-k vs SGLang v2 speed unmeasured (selection was ~54% of chain time in Forge); always groups 6
  rows per request (Forge/SGLang group from 4 requests); fixed width 16388 only matches the default context length.
- Nit: `PR_BODY.md` first line is `## Why`, no title line (smla and moe start with the plain title).

### Still required for all three before leaving draft
GPU `aklr validate --validators audit,bench` in the 0.5.23 image; a DP-attention decode server on 0.5.23 for the
2% A/B; GSM8K; `ci:gpu` label from a maintainer.
