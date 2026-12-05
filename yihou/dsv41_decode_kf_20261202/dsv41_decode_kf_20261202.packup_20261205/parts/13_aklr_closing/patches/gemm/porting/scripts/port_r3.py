"""Port the round-3 (02f7f9d) split-1 kernel changes into the vendored kernel.py of PR #511.

argv: vendored kernel.py (round-2 port), round-3 aiter _triton_kernels gemm_afp8wfp8.py, output path.
Ring kernel: + A8 (8-row M-blocks on the 16-row MFMA tile); the K split (SPLITS / RAG) stays out, as in round 2.
Ragged ring kernel: the round-3 kernel (+ PF, + A_REG), renamed, constexpr defaults dropped (as in round 2).
Tables and _launch_for are rewritten separately (TABLES below).
"""
import pathlib
import sys

vend = pathlib.Path(sys.argv[1]).read_text()
r3 = pathlib.Path(sys.argv[2]).read_text().splitlines(keepends=True)
out = pathlib.Path(sys.argv[3])


def sub(text, old, new, count=1):
    n = text.count(old)
    if n != count:
        raise SystemExit(f"expected {count} x {old!r}, found {n}")
    return text.replace(old, new)


# ---- header docstring
vend = sub(vend, """  groups; BS_UNIFORM reads the weight scales of a panel as wave-uniform dwords, AS_PAIR loads two K steps of
  activation scales per 8-byte load. B_CG streams the weight tile copies past L2.
""", """  groups; BS_UNIFORM reads the weight scales of a panel as wave-uniform dwords, AS_PAIR loads two K steps of
  activation scales per 8-byte load. B_CG streams the weight tile copies past L2. A8 (BM 16) makes the M-blocks 8
  rows: an 8-row activation copy into the 16-row MFMA tile, rows 8-15 never stored.
""")
vend = sub(vend, """  and exchanges the tile through LDS so that every lane stores 16 contiguous bytes.
""", """  and exchanges the tile through LDS so that every lane stores 16 contiguous bytes. PF reads each step's LDS
  fragments into registers during the previous step; A_REG loads the activation tiles straight into the MFMA
  operand layout and only the weight tile goes through the LDS ring.
""")

# ---- _ring_scales: the block's first row instead of pid_m * BM (A8 blocks are 8 rows)
vend = sub(vend, "def _ring_scales(as_ptr, bs_ptr, M, pid_m, pid_n, as_l", "def _ring_scales(as_ptr, bs_ptr, M, row0, pid_n, as_l")
vend = sub(vend, '    """Activation and weight scales of every K step of the ring kernel (registers)."""\n'
           "    sm = gl.minimum(pid_m * BM + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)\n",
           '    """Activation and weight scales of every K step of the ring kernel (registers); row0 is the block\'s first\n'
           '    row."""\n'
           "    sm = gl.minimum(row0 + gl.arange(0, BM, gl.SliceLayout(1, as_l)), M - 1)\n")

# ---- ring kernel: A8 (edits on the ring kernel's text only)
_a = vend.index("def _ring_kernel(")
_b = vend.index("def _ragged_ring_kernel(")
head, vend, tail = vend[:_a], vend[_a:_b], vend[_b:]
vend = sub(vend, """    SC_ORDER: gl.constexpr,
):
    # SC_ORDER > 0""", """    SC_ORDER: gl.constexpr,
    A8: gl.constexpr,
):
    # A8 (BM 16): A is copied as an 8-row tile into rows 0-7 of each A slot; rows 8-15 hold stale LDS and feed only
    # output rows >= 8 of the block, which are never stored.
    # SC_ORDER > 0""")
vend = sub(vend, """    pid_m = pid // GRID_N
    pid_n = pid % GRID_N
""", """    pid_m = pid // GRID_N
    pid_n = pid % GRID_N
    # A8: M-blocks of 8 rows (the 8-row A copy) computed on the 16-row MFMA tile; rows 8-15 are never stored.
    if A8:
        RB: gl.constexpr = 8
    else:
        RB: gl.constexpr = BM
    row0 = pid_m * RB
""")
vend = sub(vend, "_ring_scales(as_ptr, bs_ptr, M, pid_m, pid_n, as_l", "_ring_scales(as_ptr, bs_ptr, M, row0, pid_n, as_l", 2)
vend = sub(vend, "    rows = gl.minimum(pid_m * BM + lr_a, M - 1)\n", "    rows = gl.minimum(row0 + lr_a, M - 1)\n")
vend = sub(vend, """    a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, 16]), [1, 16])
    b_off = gl.max_contiguous(gl.multiple_of(b_off, [1, 16]), [1, 16])

    a_bufs = ()""", """    if A8:
        gl.static_assert((BM == 16) & (BK == 128) & ((NW == 1) | (NW == 2) | (NW == 4)))
        # One wave: a 16-byte copy per lane; more waves: 4-byte copies (an LDS DMA moves 4, 12 or 16 bytes a lane).
        AV: gl.constexpr = 16 if NW == 1 else 4
        copy8: gl.constexpr = gl.BlockedLayout([1, AV], [64 * AV // BK, BK // AV], [NW, 1], [1, 0])
        lr8 = gl.arange(0, 8, gl.SliceLayout(1, copy8))
        cols8 = gl.arange(0, BK, gl.SliceLayout(0, copy8))
        if SWZ:
            a_col8 = cols8[None, :] ^ ((lr8[:, None] % 8) * 16)
        else:
            a_col8 = cols8[None, :] + 0 * lr8[:, None]
        a_off = gl.minimum(row0 + lr8, M - 1)[:, None] * K + a_col8
        a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, AV]), [1, AV])
        AR: gl.constexpr = 8
    else:
        a_off = gl.max_contiguous(gl.multiple_of(a_off, [1, 16]), [1, 16])
        AR: gl.constexpr = BM
    b_off = gl.max_contiguous(gl.multiple_of(b_off, [1, 16]), [1, 16])

    a_bufs = ()""")
vend = sub(vend, """                a_bufs[s]._reinterpret(gl.float8e4nv, [BM, BK], lin), a_ptr, a_off + s * BK)
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * BK, cache_modifier=CM)
            gl.amd.cdna4.async_copy.commit_group()
            if SC_ORDER > 0:""", """                a_bufs[s]._reinterpret(gl.float8e4nv, [BM, BK], lin).slice(0, AR, dim=0), a_ptr, a_off + s * BK)
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                b_bufs[s]._reinterpret(gl.float8e4nv, [BN, BK], lin), b_ptr, b_off + s * BK, cache_modifier=CM)
            gl.amd.cdna4.async_copy.commit_group()
            if SC_ORDER > 0:""")
vend = sub(vend, """        a = a_bufs[s % NBUF].load(a_dot)
        b = b_bufs[s % NBUF].permute((1, 0)).load(b_dot)
        if s + NBUF - 1 < STEPS:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                a_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BM, BK], lin), a_ptr,
                a_off + (s + NBUF - 1) * BK)""", """        a = a_bufs[s % NBUF].load(a_dot)
        b = b_bufs[s % NBUF].permute((1, 0)).load(b_dot)
        if s + NBUF - 1 < STEPS:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                a_bufs[(s + NBUF - 1) % NBUF]._reinterpret(gl.float8e4nv, [BM, BK], lin).slice(0, AR, dim=0), a_ptr,
                a_off + (s + NBUF - 1) * BK)""")
vend = sub(vend, """    om = pid_m * BM + gl.arange(0, BM, gl.SliceLayout(1, mma))
    on = pid_n * BN + gl.arange(0, BN, gl.SliceLayout(0, mma))
    gl.store(
        c_ptr + om[:, None] * N + on[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=(om[:, None] < M) & (on[None, :] < N),
    )
""", """    om = row0 + gl.arange(0, BM, gl.SliceLayout(1, mma))
    on = pid_n * BN + gl.arange(0, BN, gl.SliceLayout(0, mma))
    if A8:
        om_live = (om < M) & (om < row0 + RB)
    else:
        om_live = om < M
    gl.store(
        c_ptr + om[:, None] * N + on[None, :],
        acc.to(c_ptr.dtype.element_ty),
        mask=om_live[:, None] & (on[None, :] < N),
    )
""")

vend = head + vend + tail

# ---- ragged ring kernel: the round-3 kernel, renamed, no constexpr defaults
start = next(i for i, l in enumerate(r3) if l.startswith("def _gemm_afp8wfp8_ragged_ring_kernel("))
ragged = "".join(r3[start:]).rstrip("\n") + "\n"
ragged = sub(ragged, "def _gemm_afp8wfp8_ragged_ring_kernel(", "def _ragged_ring_kernel(")
for name in ("EPI", "BS_UNIFORM", "AS_PAIR", "PF", "A_REG"):
    ragged = sub(ragged, f"    {name}: gl.constexpr = 0,\n", f"    {name}: gl.constexpr,\n")
a = vend.index("def _ragged_ring_kernel(")
b = vend.index("\n\ndef _rows(")
vend = vend[:a] + ragged + vend[b:]
out.write_text(vend)
print("ok", out)
