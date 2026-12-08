"""Make the b_shuffled kernel source from the row-major one (forge2 12-08, GEMM -> AKLR option a).

Only the weight (B) addressing changes. aiter shuffle_weight(w, (16, 16)) on an fp8 [N, K] weight stores, per 16 rows x
32 K block of 512 bytes, [k-half (2)][row (16)][16 bytes]; byte (n, k) sits at
    (n // 16) * 16 * K + (k // 32) * 512 + ((k % 32) // 16) * 256 + (n % 16) * 16 + (k % 16).
Both kernels copy B as 16-byte granules (copy layout [1, 16]), one per (weight row, 16 K bytes) of a 128-K step, and a
granule stays contiguous under the shuffle, so the copy layout, the LDS layout (incl. its XOR swizzle, which only
permutes whole granules) and the MFMA code are unchanged. A K step of BK adds BK // 32 * 512 = 16 * BK bytes instead
of BK. B_SHUF is a new constexpr of both kernels (False = the row-major code, unchanged); run() passes _B_SHUF.
usage: python3 make_bshuf_kernel.py <row-major kernel.py> <out kernel.py>   (exact-text edits, counts checked)"""
import re
import sys

src = open(sys.argv[1]).read()


def rep(old, new, count):
    global src
    k = src.count(old)
    if k != count:
        raise SystemExit(f"{old[:70]!r}: found {k}x, expected {count}")
    src = src.replace(old, new)


# docstring: the weight layout
rep('a ue8m0 scale per 1 x 32, w fp8 e4m3 [N, K] row-major with a ue8m0 scale per 32 x 32 block ([N / 32, K / 32]).\n',
    'a ue8m0 scale per 1 x 32, w fp8 e4m3 [N, K] with a ue8m0 scale per 32 x 32 block ([N / 32, K / 32]); this source\n'
    'reads w in aiter shuffle_weight(w, (16, 16))\'s layout (_B_SHUF = True, the b_shuffled layout variant): per 16 rows x\n'
    '32 K, a 512-byte block [k-half][row][16 bytes]. Only the weight addressing differs from the row-major source.\n', 1)
# 1 the constexpr on both kernels (after their last constexpr parameter)
rep("    SC_ORDER: gl.constexpr,\n    A8: gl.constexpr,\n):", "    SC_ORDER: gl.constexpr,\n    A8: gl.constexpr,\n    B_SHUF: gl.constexpr,\n):", 1)
rep("    PF: gl.constexpr,\n    A_REG: gl.constexpr,\n):", "    PF: gl.constexpr,\n    A_REG: gl.constexpr,\n    B_SHUF: gl.constexpr,\n):", 1)
# 2 the per-lane granule offset and the per-step advance (both kernels)
B_OFF = "    b_off = nrow[:, None] * K + b_col\n"
B_OFF_NEW = (
    "    if B_SHUF:\n"
    "        # aiter shuffle_weight (16, 16): granule (row n, K bytes c..c+15 of this step) at\n"
    "        # (n // 16) * 16K + (c // 32) * 512 + ((c % 32) // 16) * 256 + (n % 16) * 16; c's low 4 bits stay contiguous\n"
    "        b_off = ((nrow[:, None] // 16) * (16 * K) + (b_col // 32) * 512 + ((b_col % 32) // 16) * 256\n"
    "                 + (nrow[:, None] % 16) * 16 + (b_col % 16))\n"
    "        KB: gl.constexpr = 16 * BK  # bytes per K step: BK // 32 blocks of 512\n"
    "    else:\n"
    "        b_off = nrow[:, None] * K + b_col\n"
    "        KB: gl.constexpr = BK\n")
rep(B_OFF, B_OFF_NEW, 2)
# 3 every weight copy offset: b_off + <step expr> * BK  ->  * KB
pat = re.compile(r"b_off \+ (s \* BK|\(s \+ NBUF - 1\) \* BK|\(s \+ NBUF\) \* BK)")
n = len(pat.findall(src))
if n != 8:
    raise SystemExit(f"weight copy offsets: found {n}, expected 8")
src = pat.sub(lambda m: "b_off + " + m.group(1)[:-len("BK")] + "KB", src)
# 4 the launcher passes the layout
rep('                "PF": pf, "A_REG": a_reg, "num_warps": wm * wn, "waves_per_eu": wpe}\n',
    '                "PF": pf, "A_REG": a_reg, "B_SHUF": _B_SHUF, "num_warps": wm * wn, "waves_per_eu": wpe}\n', 1)
rep('            "A8": a8, "num_warps": wm * wn, "waves_per_eu": wpe}\n',
    '            "A8": a8, "B_SHUF": _B_SHUF, "num_warps": wm * wn, "waves_per_eu": wpe}\n', 1)
rep("\n\ndef _rows(ms, cfg):", "\n\n# the weight's layout this source reads: aiter shuffle_weight(w, (16, 16)) (the b_shuffled variant)\n_B_SHUF = True\n\n\ndef _rows(ms, cfg):", 1)
if "* BK," in src.replace("a_off", "").split("b_off")[0] and False:
    pass
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
