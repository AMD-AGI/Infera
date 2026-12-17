"""CPU-only checks for patches-fp4dispatch (pure Python: no torch / numpy needed).

1. Packed layout (``layout`` / ``row_bytes``, pulled out of routed_mxfp4_gather.py with
   ``ast``): plane offsets for GLM-5.2 (H 6144, top-k 8 + 1 fused shared), 4-byte
   alignment of the int32 / fp32 planes, 16-byte chunks, wire bytes vs bf16.
2. Gather + unpack index math: every rank's chunk, concatenated as the all-gather does,
   unpacked with the same formulas as ``_unpack_fp4_kernel`` / ``_unpack_bf16_kernel``,
   gives back every rank's rows in rank order (byte-exact), pad rows blanked as
   ``_stage_meta_kernel`` blanks them.
3. MXFP4 numerics (bit-level model of AITER's HIP quant: amax floor 1e-10, RoundUp
   e8m0 scale ceil_pow2(fp32(amax * fp32(1/6))), round-to-nearest-even e2m1):
   a) the e2m1 decode in ``_unpack_bf16_kernel`` equals AITER's mxfp4 table for all 16
      codes;
   b) dequantized values are exact in bf16;
   c) bf16 mode is lossless: quantizing the dequantized rows again gives the same
      dequantized values (the scale may drop by one when the group max rounds to 3),
      over random and edge-case groups.

Run:  python3 -I tests/test_fp4dispatch_cpu.py
"""

from __future__ import annotations

import ast
import math
import random
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent / "srt/models/deepseek_common/amd/routed_mxfp4_gather.py"


# --------------------------------------------------------------------------- helpers


def _load_pure(names):
    """Top-level functions / NamedTuples ``names`` of the module, compiled without its
    torch / triton imports."""
    src = MODULE.read_text()
    tree = ast.parse(src)
    keep = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names
    ]
    mod = ast.Module(body=keep, type_ignores=[])
    ns = {"NamedTuple": __import__("typing").NamedTuple, "_GROUP": 32}
    exec(compile(mod, str(MODULE), "exec"), ns)
    return ns


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def bf16(x: float) -> float:
    """Round to bf16 (RNE), returned as a float."""
    u = f32_bits(f32(x))
    if (u & 0x7F800000) == 0x7F800000:
        return bits_f32(u)
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return bits_f32(u)


def is_bf16(x: float) -> bool:
    return bf16(x) == x


E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
INV_MAX_POS = f32(1.0 / 6.0)  # 0x3E2AAAAB
AMAX_FLOOR = f32(1e-10)


def e8m0_roundup(amax: float) -> int:
    """aiter::fp_f32_to_e8m0_scale<RoundUp, FP4_E2M1>: the e8m0 byte."""
    u = f32_bits(f32(amax * INV_MAX_POS))
    e = (u >> 23) & 0xFF
    if e < 0xFF and (u & 0x7FFFFF):
        e += 1
    return e


def rne_e2m1(v: float) -> int:
    """|v| <= 6 (RoundUp guarantees it) -> 4-bit code, round to nearest, ties even."""
    sign = 8 if math.copysign(1.0, v) < 0 else 0
    a = abs(v)
    best = None
    for code, val in enumerate(E2M1):
        d = abs(a - val)
        if best is None or d < best[0] or (d == best[0] and code % 2 == 0):
            best = (d, code)
    return sign | best[1]


def quant_group(xs):
    amax = AMAX_FLOOR
    for x in xs:
        amax = max(amax, abs(x))
    e = e8m0_roundup(amax)
    scale = 2.0 ** (e - 127)
    return e, [rne_e2m1(x / scale) for x in xs]


def decode_kernel(nib: int) -> float:
    """The e2m1 decode of _unpack_bf16_kernel."""
    mag = nib & 7
    e = mag >> 1
    m = float(mag & 1)
    pw = 0.5 if e == 1 else (1.0 if e == 2 else 2.0)
    val = m * 0.5 if e == 0 else (2.0 + m) * pw
    return -val if nib & 8 else val


def dequant_group(e: int, codes):
    scale = bits_f32(e << 23)  # the kernel's (sb << 23) bitcast
    return [decode_kernel(c) * scale for c in codes]


# --------------------------------------------------------------------------- tests


def test_layout():
    ns = _load_pure({"Layout", "layout", "row_bytes"})
    layout, row_bytes = ns["layout"], ns["row_bytes"]
    assert row_bytes(6144, 9) == 3072 + 192 + 72 == 3336
    for rows in (1, 3, 4, 14, 16, 56, 64, 256):
        lay = layout(rows, 6144, 9)
        assert lay.qb == 3072 and lay.g == 192
        assert lay.s_off == rows * 3072
        assert lay.i_off == lay.s_off + rows * 192
        assert lay.w_off == lay.i_off + rows * 36
        assert lay.end == lay.w_off + rows * 36 == rows * 3336
        assert lay.i_off % 4 == 0 and lay.w_off % 4 == 0
        assert lay.chunk % 16 == 0 and lay.end <= lay.chunk < lay.end + 16
    lay = layout(64, 6144, 9)
    ratio = (64 * 6144 * 2) / lay.chunk
    print(f"  layout ok: 64 rows/rank -> {lay.chunk} B/rank vs bf16 {64 * 12288} B ({ratio:.2f}x fewer)")
    return layout


def _decode_unpack(gathered: bytes, world: int, lay, g: int):
    """Byte sources of gathered row g per the _unpack_fp4_kernel formulas."""
    rank, r = divmod(g, lay.rows)
    base = rank * lay.chunk
    k4 = 4 * lay.topk
    q = gathered[base + r * lay.qb : base + (r + 1) * lay.qb]
    s = gathered[base + lay.s_off + r * lay.g : base + lay.s_off + (r + 1) * lay.g]
    i = gathered[base + lay.i_off + r * k4 : base + lay.i_off + (r + 1) * k4]
    w = gathered[base + lay.w_off + r * k4 : base + lay.w_off + (r + 1) * k4]
    return q, s, i, w


def test_gather_unpack(layout):
    rnd = random.Random(1)
    hidden, topk, world = 256, 9, 4
    for rows, n_real in ((4, 4), (8, 5), (12, 12), (16, 1)):
        lay = layout(rows, hidden, topk)
        chunks, expect = [], []
        for rank in range(world):
            buf = bytearray(rnd.getrandbits(8) for _ in range(lay.chunk))  # stale pool
            for r in range(rows):
                q = bytes(rnd.getrandbits(8) for _ in range(lay.qb))
                s = bytes(rnd.randrange(100, 140) for _ in range(lay.g))
                ids = [rnd.randrange(257) for _ in range(topk)]
                ws = [rnd.random() for _ in range(topk)]
                if r >= n_real:  # _stage_meta_kernel on a pad row
                    q, s = bytes(lay.qb), bytes(lay.g)
                    ids, ws = list(range(topk)), [0.0] * topk
                ib = struct.pack(f"<{topk}i", *ids)
                wb = struct.pack(f"<{topk}f", *ws)
                buf[r * lay.qb : (r + 1) * lay.qb] = q
                buf[lay.s_off + r * lay.g : lay.s_off + (r + 1) * lay.g] = s
                buf[lay.i_off + r * 4 * topk : lay.i_off + (r + 1) * 4 * topk] = ib
                buf[lay.w_off + r * 4 * topk : lay.w_off + (r + 1) * 4 * topk] = wb
                expect.append((q, s, ib, wb))
            chunks.append(bytes(buf))
        gathered = b"".join(chunks)  # aiter all-gather: rank r at r * chunk
        for g in range(world * rows):
            assert _decode_unpack(gathered, world, lay, g) == expect[g], (rows, g)
    print("  gather/unpack index math ok (4 ranks, pad rows blanked)")


def test_decode_table():
    table = E2M1 + [-v for v in E2M1]
    for nib in range(16):
        got = decode_kernel(nib)
        assert got == table[nib] and math.copysign(1, got) == math.copysign(1, table[nib])
    print("  e2m1 decode == aiter mxfp4 table (16 codes)")


def _groups(rnd):
    yield [0.0] * 32  # all-zero group: amax floor
    for k in (-20, -3, 0, 1, 7):  # group max exactly 6 * 2^k, 3 * 2^k, 3.5 * 2^k
        for top in (6.0, 3.0, 3.5, 5.0, 4.0, 2.9999):
            g = [bf16(rnd.uniform(-1, 1) * 2.0**k) for _ in range(31)] + [bf16(top * 2.0**k)]
            yield g
    for _ in range(20000):
        k = rnd.randint(-30, 10)
        dist = rnd.random()
        if dist < 0.3:
            g = [bf16(rnd.gauss(0, 1) * 2.0**k) for _ in range(32)]
        elif dist < 0.6:
            g = [bf16(rnd.uniform(-1, 1) * 2.0**k) for _ in range(32)]
        else:  # heavy tail: one outlier
            g = [bf16(rnd.gauss(0, 0.05) * 2.0**k) for _ in range(32)]
            g[rnd.randrange(32)] = bf16(rnd.choice((-1, 1)) * rnd.uniform(1, 20) * 2.0**k)
        yield g


def test_bf16_mode_is_lossless():
    rnd = random.Random(7)
    n = scale_drops = 0
    for g in _groups(rnd):
        e1, c1 = quant_group(g)
        d1 = dequant_group(e1, c1)
        assert all(is_bf16(v) for v in d1), "dequantized value not exact in bf16"
        e2, c2 = quant_group(d1)
        d2 = dequant_group(e2, c2)
        assert d2 == d1, (g, e1, e2)
        assert e2 in (e1, e1 - 1) or max(abs(v) for v in g) == 0.0
        scale_drops += e2 != e1
        n += 1
    print(f"  bf16 mode lossless on {n} groups (scale one lower on {scale_drops}: max code 3)")


def test_files_parse():
    root = HERE.parent
    for p in sorted(root.rglob("*.py")):
        ast.parse(p.read_text(), filename=str(p))
    print(f"  {len(list(root.rglob('*.py')))} patch .py files parse")


def main() -> int:
    print("test_fp4dispatch_cpu")
    layout = test_layout()
    test_gather_unpack(layout)
    test_decode_table()
    test_bf16_mode_is_lossless()
    test_files_parse()
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
