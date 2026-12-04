# Forge experience ledger

## Recent iterations
- iter 1: KEPT — new best mean case speedup=1.001183x
    files: aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py | changed
    - m_fin = gl.full([FOLD_NU], float("-inf"), gl.float32, layout=row_l)
    - m_s = gl.amd.cdna4.buffer_load(
    - ptr=pm_row, offsets=h + s * pm_stride_s, mask=hmask,
    - other=float("-inf"), cache=".cv",
    - m_fin = gl.maximum(m_fin, m_s)
    - if HAS_SINK:
    - sink = (
- iter 2: REVERT (correct but not faster): mean case speedup=1.000373x vs best=1.001183x
    files: sparse_mla_decode.py | changed
- iter 4: REVERT (correct but not faster): mean case speedup=1.001736x vs best=1.001183x
    files: aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py | changed
    + nx_g = k_rng_slot0
    + nx_r = k_rng_rope0
    + nx_c = k_rng_col0
    + nx_q = gl.zeros([BLOCK_M, HEAD_SIZE], q_ptr.dtype.element_ty, layout=cfg.blocked_q)
    - if rc_main_lo < rc_main_hi:
    - p_g, p_r, p_c = _dsv4_slot_ids(
    + if sub == 0:
- iter 5: REVERT (correct but not faster): mean case speedup=0.999945x vs best=1.001183x
    files: aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py | changed
    - if FOLD_SPLITS >= 4:
    + FOLD_BATCH: gl.constexpr = (FOLD_SPLITS >= 4) and (
    + (BLOCK_M == 64) or (FOLD_SPLITS == 5) or (FOLD_SPLITS == 10)
    + if FOLD_BATCH:
- iter 6: KEPT — new best mean case speedup=1.013107x
    files: aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla.py | changed; aiter/ops/triton/attention/pa_decode_sparse.py | changed
    - the current tile, so the in-flight tile needs no back-edge copy.
    + the current tile (1) or before it (3: the stage also covers their latency),
    + so the in-flight tile needs no back-edge copy.
    + if PREFETCH == 3:
    + cur = tile
    + tile = _dsv4_gather(
    + ids = _dsv4_slot_ids(
- iter 7: KEPT — new best mean case speedup=1.015594x
    files: aiter/ops/triton/attention/pa_decode_sparse.py | changed
    - DSV4_PREFETCH=True,
    + DSV4_PREFETCH=3,
