# Adversarial review r3 of the 5 AKLR draft PRs (read-only), 2026-12-05

Reviewed the new commits on `dorado269/AKLR dsv41-decode-*` against the previous heads, the round-3 Forge packs, and
`/var/tmp/yihou/aklr_node/cov/points_by_contract.txt` (c320 trace on 0.5.23). No GPU, nothing compiled.

| op | PR | old head -> new head | GitHub head / draft | blocking defects in the new commits |
|---|---|---|---|---|
| mhc | #510 | 753e5461 -> ddc56a8ee | ddc56a8ee / draft | none found |
| smla | #512 | 185aab284 -> f0b8c6136, 59449fc40 | 59449fc40 / draft | none found |
| gemm | #511 | bdd656697 -> 600448ee5 | 600448ee5 / draft | none found (one PR-body wording nit) |
| moe | #513 | 091875f20 -> 95d358ca2 | 95d358ca2 / draft | none in the commit; the op still serves 2 of 21 rows (disclosed) |
| indexer | #514 | d37381b04 -> 9626d36fa | 9626d36fa / draft | none found |

All 6 new commits: author and Signed-off-by `yihou <yihou@amd.com>`, no Co-Authored-By. GitHub PR bodies equal the
local `PR_BODY.gh.md` for mhc/gemm/smla/moe; for indexer the GitHub body equals `indexer/PR_BODY.md` (the local
`PR_BODY.gh.md` is the stale 12-04 copy; nit, local only).

## Method

- Round-3 Forge trees rebuilt independently (in memory) by applying r3 patches 0002..N onto the round-2 sources:
  mhc onto `review_scratch/dsv41_mhc_boundary_decode`, smla onto `review_scratch/dsv41_sparse_mla_decode`, gemm onto
  `forge/ab_overlay5/src/dsv41_mxfp8_gemm_decode` (950c607). Every file matched the porters' rebuilt trees byte for byte
  (`mhc/r3/ws`, `smla/r3/work`, `gemm/r3/eng`). moe and indexer patches read directly (2 and 7 commits).
- Kernel identity: AST of every `@jit` function, port (schema JSON at the new head) vs Forge r3, plus the
  delta-of-deltas: deviations port-vs-Forge at r3 compared with the same at r2.
- Schemas: everything outside `kernel` compared old vs new; workloads compared with the points file.

## mhc (`deepseek_v4_hc_boundary_norm_mxfp8@1.0`, c422fca7)

- Non-kernel JSON identical to 302dc229 (same 21 workloads 6..240). `requires` triton only; imports triton/gluon/torch.
- Kernel: 46 jit functions, 45 AST-identical to Forge 3391e7d; `_k2_sinkhorn_row` differs only by
  `_hb._hc_rcp` -> `_hc_rcp` (same as r2). Not ported: `_k2_kernel_kw2` (disclosed) and 4 prefill/unused functions.
- Host `run` vs Forge `entry`: same plan (xa/nf/rx/seg/rb/psq_ok/kw), kw2 branch removed; M in `_K2_KW_SKIP` (144, 192)
  runs `_k2_kernel`, other kw-eligible M run `_k2_kernel_kw`. Matches the PR body.
- `_HC_BOUNDARY_NO_FMA_M = (84, 144, 180)` reaches the routes those M take: M 84 K-split (`_gl_ksplit_fma(84)` was True),
  M 144/180 persist (4, 1, 1). persist2 (`_HC_BOUNDARY_GL_PERSIST2_FMA`, M 193-240) unaffected; none of the three M is there.
- No cross-call state: only `functools.cache _num_cus` (int).
- Coverage vs points: served 18 + inaccurate {84, 144, 180} = the 21 schema rows; 264..1536 no_workload, not added
  (disclosed: no kernel measurement there).
- PR body: states kw2 not ported, W_LATE (36/42) timed only on kw2, Forge 2.04/2.03x not the ported kernel's,
  FMA change a candidate with the M 144 mechanism unestablished. Honest.
- Open (GPU): accuracy/speed at 21 rows, whether 84/144/180 pass unfused. `llvm_fn_attrs` exists in the AMD backend of
  the Triton 3.8.0 in `gemm/venv` (`backends/amd/compiler.py:110`); whether that build equals the 0.5.23 image's is not checked.

## smla (`dsv4_sparse_decode@1.0`, c948cc26 / 11913c73)

- f0b8c6136: non-kernel JSON identical to the old schemas; both schemas carry the same `kernel.py`/`sparse_mla.py`.
  `sparse_mla.py` deviations from Forge 5385992 = exactly the r2 deviation set (49 diff lines: 3 aiter imports ->
  inlined `strip_annotate`/`remap_xcd`, `make_kernel_repr` dropped). `kernel.py` plan diff vs r2 port equals Forge's
  driver diff: row 24 (5, 16) was (10, 64); `_MX_QK_ROWS = {180, 192, 240}` at 64 heads; DSV4_PREFETCH 3 / 1 (mx_qk) for
  64-head blocks, 1 for 32-head, 0 at prefill; ROW_CROSS walk level 3.
- No cross-call state: per-call `torch.zeros` counters kept; cached `_device`, `_triton_ge_38`, `_launch_config` (no tensors).
- 59449fc40 (route): the old guard `k_cache.dtype != torch.uint8` is the 0-dispatch cause I can confirm by reading
  0.5.23: `get_key_buffer` returns `kv_buffer[..].view(self.dtype)` when store_dtype != dtype
  (`sglang_0523/.../deepseek_v4_memory_pool.py:367-371`) and SGLang's own path does `.view(torch.uint8)`
  (`hip_flash_mla.py`). New guard: element_size()==1 for both pools, then `.view(torch.uint8)` (same bytes/strides).
  Added int32 checks on both index lists (stricter than before). Called only when `extra_k_cache is not None`, so
  the guard's attribute access on it is safe. `_GUARDS_TRACED` / `_LOGGER` are log-only and only under AKLR_TRACE;
  `tracer.op(contract, None, reason)` matches `Trace.op`'s signature (`_trace.py:71`).
- Compile risk (porter's top item): the Triton 3.8.0 in `gemm/venv` has `gl.amd.cdna4.get_mfma_scale_layout(dot_operand_layout,
  shape, scale_factor=32)`, `compute_efficient_padded_shared_layout(dot_operand_layout, shape, dtype, is_k_contig=True)`
  and `mfma_scaled(...)`, matching the call forms at `sparse_mla.py:519-527,1104-1111`. Not compiled; image build not compared.
- No smla line in the points file (consistent with 0 dispatches). D's real shapes still unknown until an AKLR_TRACE run.
- PR body: honest; states Forge's numbers were measured with Forge's cached counter, not the shipped per-call zeroing.

## gemm (`mxfp8_linear@1.0`, 5 schemas, one shared `kernel.py`)

- Kernel vs Forge 02f7f9d: `_paired_a_scales`, `_uniform_b_scales`, `_ragged_ring_kernel` (incl. PF, A_REG) AST-identical;
  `_ring_scales` same 8-line SOFF/SPLITS removal as r2; `_ring_kernel` deviations are only split-K/RAG removal
  (STEPS, KOFF/SOFF, split fold, `row0 >= M` early exit that Forge has only under SPLITS > 1); A8 path kept.
- Tables: every Forge r3 split-1 `_RING_ROWS` / `_RAGGED_ROWS` entry equals the port's `_RING` / `_RAGGED`
  (0 mismatches, no extra rows, no K-split row); ragged checked before ring as in Forge. `_launch_for` caches configs only.
- Workloads 73 -> 118; every schema row appears in the points file (none invented). Rows the points list as no_workload
  and that stay out all have Forge r3 < 1.05x or no split-1 config: wq_b 36/42/60 (1.029/1.003/1.042), wqkv_a 84/96
  (1.043/1.041), gate_up 180/192 (1.003/0.996), wo_b 168/180/192 (1.027/1.023/1.002), wo_b 6-120/240 and gate_up
  72-120 (K-split). Drops wqkv_a 36/72/120, wq_b 18: configs unchanged r2->r3 (checked). Kept wqkv_a 6/192/240: configs
  changed (checked).
- Draft rows (47): `_DRAFT` maps each to the next listed verify row <= 11 up; never timed anywhere (disclosed).
- Nit (PR body + report): "Verify rows: + gate_up 18, 60 and 240" - gate_up 240 was already a workload in bdd656697
  (validated 1.128x); r3 changed its config (ring 64x64 -> ragged 64+16 PF), it did not add the row. The 73 -> 118 count is right.

## moe (`fused_moe@1.0`, b542b8c7)

- Only change: `_G2_BN512_ROWS = frozenset((528,))` and `bn = 512` after the BN128 override, plus docstring; equals
  Forge 43cfc93 (`(5120, 2304) and token_num in _DSV41_G2_BN512_ROWS`), same order. Non-kernel JSON identical, 21 workloads.
- Coverage: matches points (served 24, 528; not_qualified 19; no_workload 1056-6144).
- Not a commit defect, but the reason the PR cannot leave draft: 19 of 21 rows below 1.05x on 0.5.23; round 3 only
  touched 528 (new kernel unmeasured). PR body says so.
- Porter wrote `/tmp/yihou_k.py` outside its workspace (disclosed).

## indexer (`dsv4_indexer_{source,plain}_verify@1.0`)

- Schemas: only `table_columns` 16388 -> 16452, workloads' `n_pages` 16388 -> 16452 (`n_pages` is `any_size`, so the
  server's 1398769 still matches), `seq_lens` hi = 64 * (16452 - 4), axis description, name. Kernel sources unchanged.
- 16452 is first-hand confirmed: the points file names the server's call `table_columns16452` for both contracts.
- Rows: schema has 21 rows (6..240); the c320 trace saw only multiples of 12 up to 240 (plus 264+), so rows 6/18/30/42
  had no call at c320. Harmless; noted.
- Round 3 not ported: verified - 0002/0004/0006-0008 touch only `candidate_blocks_hip.py`, 0003/0005 only top-k
  wrappers in `indexer_decode.py` (SGLang top-k v2 JIT HIP patches); nothing in the row-group logits kernel. The PR body
  states Forge's 1.34/1.41x does not apply. Owner decision still open.
- PR body (GitHub) has the "Since d37381b" section; GPU numbers labelled as the old 16388 width.

## Common open items (all GPU)

`aklr validate --validators audit,bench` on the 0.5.23 image for every new schema; AKLR_TRACE e2e at c320; per-op
on/off A/B; branches still based on `61fb0fce4` (upstream main `13fecdce7`).

## Reviewer note

One accidental write outside the review file: a shell redirect created an empty `/dev/shm/x` (2026-12-05). Left in
place (no deletes outside yihou dirs).
