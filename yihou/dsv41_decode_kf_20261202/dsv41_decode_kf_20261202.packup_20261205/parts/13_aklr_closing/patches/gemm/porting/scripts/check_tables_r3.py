"""Check kernel_src_r3 tables == round-3 gemm_decode.py split-1 Gluon rows (after the same tuple mapping)."""
import ast, re, sys, pathlib
gd = pathlib.Path(sys.argv[1]).read_text(); kp = pathlib.Path(sys.argv[2]).read_text()
def grab(src, name):
    i = src.index(f"\n{name} = {{"); j = src.index("\n}\n", i)
    ns = {"_rows": lambda ms, cfg: {m: cfg for m in ms}}
    exec(src[i:j+3], ns); return ns[name]
r3ring, r3rag = grab(gd, "_RING_ROWS"), grab(gd, "_RAGGED_ROWS")
vring, vrag = grab(kp, "_RING"), grab(kp, "_RAGGED")
exp_ring = {}
for nk, rows in r3ring.items():
    for m, c in rows.items():
        c = list(c); g = lambda i, d=0: c[i] if len(c) > i else d
        if g(12, 1) != 1: continue  # split-K rows stay out
        exp_ring.setdefault(nk, {})[m] = tuple(c[:9]) + (g(9), g(10), g(11), g(13), g(14))
exp_rag = {nk: {m: tuple(c[:10]) + tuple((list(c) + [0]*5)[10:15]) for m, c in rows.items()} for nk, rows in r3rag.items()}
# ragged rows win over ring rows in entry(): drop shadowed ring rows from the expectation
for nk, rows in exp_rag.items():
    for m in rows: exp_ring.get(nk, {}).pop(m, None)
ok = True
for name, e, v in (("ring", exp_ring, vring), ("ragged", exp_rag, vrag)):
    for nk in sorted(set(e) | set(v)):
        for m in sorted(set(e.get(nk, {})) | set(v.get(nk, {}))):
            a, b = e.get(nk, {}).get(m), v.get(nk, {}).get(m)
            if a != b: ok = False; print("DIFF", name, nk, m, "r3", a, "vendored", b)
print("tables match r3 split-1 rows" if ok else "MISMATCH")
